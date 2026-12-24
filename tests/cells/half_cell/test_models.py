"""The RFBniCS models: units, structure, schedules and post-processing."""

import dataclasses

from mpi4py import MPI

import dolfinx.fem
import dolfinx.la
import numpy as np
import pytest
import sympy.physics.units as syu
import ufl
from sumfem.discrete import DomainMaps, discretize
from sumfem.electrochemistry import (
    Electrolyte,
    FiberCorrelation,
    NernstButlerVolmer,
    PowerLawMassTransfer,
    SupportedElectrolyte,
)
from sumfem.models import (
    BoundaryFlux,
    BrinkmanForchheimer,
    Darcy,
    GradDiv,
    NavierStokes,
)
from sumfem.solvers import BDF, Simulation
from sumfem.symbolic import Clock, Domain, Field, Parameter, Subdomain, build_system
from sumfem.symbolic.si import CONCENTRATION

from rfbnics.cells import DiscontinuousHalfCell, FiniteVolumeHalfCell, HalfCell, RedoxHalfCell
from rfbnics.materials import RedoxCouple


def test_half_cells_have_consistent_units(reference):
    line = Domain("cell", "interval")
    cell = reference.half_cell(line)
    assert [f.name for f in cell.model.equations] == [
        "phi_s",
        "phi_l",
        "c_V2",
        "c_V3",
        "c_H",
        "c_HSO4",
    ]
    # The gauge is not yet available in 1D
    assert cell.gauge is None
    with pytest.raises(ValueError, match="not yet available for 1D"):
        reference.half_cell(line, gauge=True)
    with pytest.raises(ValueError, match="no free constant"):
        reference.half_cell(line, applied_voltage=0.5, gauge=True)
    with pytest.raises(ValueError, match="markers of the membrane"):
        reference.half_cell(line, membrane=None, gauge=True)
    reference.assert_consistent(cell.model)

    rect = Domain("cell", "quadrilateral")
    viscosity, density = reference.fluid(rect)
    electrode = reference.electrode(rect)
    p = Field("p", rect, ("Lagrange", 1), unit=syu.pascal)
    inflow = Parameter("u_in", rect, default=1e-7, unit=syu.m / syu.second)
    darcy = Darcy("darcy", p, electrode.medium.permeability, viscosity)
    reference.assert_consistent(darcy + BoundaryFlux("inflow", p, inflow, ("Inlet",)))
    cell = reference.half_cell(
        rect,
        electrode,
        velocity=darcy.superficial_velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        proton_flux="H",
        density=density,
        viscosity=viscosity,
    )
    assert cell.gauge is not None and cell.gauge.domain.tdim == 1
    assert reference.half_cell(rect, electrode, gauge=False).gauge is None
    assert reference.half_cell(rect, electrode, applied_voltage=0.5).gauge is None
    reference.assert_consistent(cell.model)
    # The flow is data for the electrochemistry
    assert list(build_system(cell.model).known_coefficients) == ["p"]

    box = Domain("cell", "tetrahedron")
    viscosity, density = reference.fluid(box)
    electrode = reference.electrode(box, ("Electrode",))
    channels = ("InletChannel", "OutletChannel")
    u = Field("u", box, ("Lagrange", 2, (3,)), unit=syu.m / syu.second, scale=1e-7)
    p = Field("p", box, ("Lagrange", 1), unit=syu.pascal)
    flow = BrinkmanForchheimer(
        "porous_flow",
        u,
        p,
        electrode.porosity,
        electrode.medium.permeability,
        electrode.medium.forchheimer,
        viscosity,
        density,
        markers=("Electrode",),
    ) + NavierStokes("channel_flow", u, p, viscosity, density, markers=channels)
    flow += GradDiv("grad_div", u, 1e-3 * viscosity)
    reference.assert_consistent(flow)
    cell = reference.half_cell(
        box,
        electrode,
        channels=channels,
        velocity=u,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        proton_flux="H",
        density=density,
        viscosity=viscosity,
    )
    reference.assert_consistent(cell.model)
    names = [m.name for m in cell.model.components]
    assert "cell_V2_transport" in names
    assert "cell_H_storage_Electrode" in names
    assert "cell_H_storage_InletChannel_OutletChannel" in names
    assert "cell_electrolyte_channels" in names
    # The channels hold electrolyte but no solid
    assert isinstance(cell.phi_s.domain, Subdomain)
    assert cell.phi_s.domain.parent is box
    assert cell.phi_s.domain.parent_markers == ("Electrode",)
    assert cell.phi_l.domain is box


def test_shared_parameters_are_used_as_given(reference):
    rect = Domain("cell", "quadrilateral")
    viscosity, density = reference.fluid(rect)
    p = Field("p", rect, ("Lagrange", 1), unit=syu.pascal)
    electrode = reference.electrode(rect)
    darcy = Darcy("darcy", p, electrode.medium.permeability, viscosity)
    current = Parameter("j", rect, default=0.5, unit=syu.ampere / syu.m**2)
    tank = Parameter("tank_V2", rect, default=300.0, unit=CONCENTRATION)
    cell = reference.half_cell(
        rect,
        electrode,
        velocity=darcy.superficial_velocity,
        mass_transfer=FiberCorrelation(),
        density=density,
        viscosity=viscosity,
        current=current,
        reservoir={**reference.RESERVOIR, "V2": tank},
    )
    parameters = build_system(cell.model + darcy).parameters
    assert parameters["electrolyte.viscosity"] is viscosity
    assert parameters["electrode.porosity"] is electrode.porosity
    assert "darcy.viscosity" not in parameters
    assert cell.current is current and parameters["j"] is current
    assert "cell.current" not in parameters
    assert cell.inlet["V2"] is tank


def test_the_equilibrium_potential_follows_the_reservoir(reference):
    """Nernst's potential and the reservoir concentrations take the values set
    on the discretization, e.g. by a tank, not those the cell was built with."""
    cell, disc, _ = create_simulation(reference, reference.interval(num_cells=10))
    before = cell.equilibrium_potential(disc)
    doubled = 2.0 * cell.reservoir_concentration("V3", disc)
    disc.set({cell.inlet["V3"]: doubled})
    assert cell.reservoir_concentration("V3", disc) == pytest.approx(doubled)
    P = reference.PARAMETERS
    shift = P["R"] * P["T"] / P["F"] * np.log(2.0)
    assert cell.equilibrium_potential(disc) - before == pytest.approx(shift, rel=1e-6)


def test_a_half_cell_builds_the_kinetics_it_is_given(reference):
    """The half-cell creates its reaction from the class of its kinetics,
    with the cell's parameters and mass transfer."""
    domain = Domain("cell", "interval")
    velocity = Field("u", domain, ("Lagrange", 1, (1,)), unit=syu.m / syu.second)
    cell = reference.half_cell(
        domain,
        kinetics=NernstButlerVolmer,
        velocity=velocity,
        mass_transfer=PowerLawMassTransfer(1.1e-3, 0.984),
    )
    assert type(cell.reaction) is NernstButlerVolmer
    assert isinstance(cell.reaction.mass_transfer, PowerLawMassTransfer)
    reference.assert_consistent(cell.model)


def test_half_cell_errors(reference):
    domain = Domain("cell", "interval")
    with pytest.raises(ValueError, match="needs a velocity"):
        reference.half_cell(domain, mass_transfer=FiberCorrelation())
    with pytest.raises(ValueError, match="needs a velocity"):
        reference.half_cell(domain, outlet=("Outlet",))
    with pytest.warns(UserWarning, match="velocity but no mass transfer"):
        reference.half_cell(domain, velocity=ufl.as_vector((1e-4,)))
    with pytest.raises(ValueError, match="degree of one or higher"):
        reference.half_cell(domain, concentration_degree=0)
    with pytest.raises(ValueError, match="needs the protons 'SO4'"):
        reference.half_cell(domain, proton_flux="SO4")
    with pytest.raises(TypeError, match="abstract"):
        HalfCell(
            domain,
            Electrolyte("electrolyte", domain, reference.IONS),
            reference.RESERVOIR,
            reference.COUPLE,
            reference.electrode(domain),
        )


def test_the_protons_may_have_any_name(reference):
    """The ion that carries the membrane current is the one named, here
    protons called "Hp"."""
    domain = Domain("cell", "interval")
    ions = [
        dataclasses.replace(ion, name="Hp") if ion.name == "H" else ion for ion in reference.IONS
    ]
    reservoir = {("Hp" if ion == "H" else ion): c for ion, c in reference.RESERVOIR.items()}
    cell = reference.half_cell(domain, ions=ions, reservoir=reservoir, proton_flux="Hp")
    components = {c.name: c for c in cell.model.components}
    (test_function,) = components["cell_proton_flux"].form.arguments()
    assert test_function == cell.concentrations["Hp"].v
    reference.assert_consistent(cell.model)


def test_the_cell_binds_its_concentrations_to_a_copy_of_the_electrolyte(reference):
    """Two cells may share one electrolyte, and with it its parameters."""
    domain = Domain("cell", "interval")
    electrolyte = Electrolyte("electrolyte", domain, reference.IONS)
    first, second = (
        RedoxHalfCell(
            domain,
            electrolyte,
            reference.RESERVOIR,
            reference.COUPLE,
            reference.electrode(domain),
        )
        for _ in range(2)
    )
    assert first.electrolyte is not electrolyte
    assert first.electrolyte.T is electrolyte.T is second.electrolyte.T
    assert first.electrolyte.concentration("V2") is first.concentrations["V2"]
    with pytest.raises(ValueError, match="already"):
        RedoxHalfCell(
            domain,
            first.electrolyte,
            reference.RESERVOIR,
            reference.COUPLE,
            reference.electrode(domain),
        )


def test_concentrations_take_their_own_degree(reference):
    domain = Domain("cell", "interval")
    cell = reference.half_cell(domain, potential_degree=1, concentration_degree=2)
    assert cell.phi_l.ufl_element().embedded_superdegree == 1
    for c in cell.concentrations.values():
        assert c.ufl_element().embedded_superdegree == 2


def test_the_couple_is_oxidized_or_reduced_on_discharge(reference):
    """On discharge the current enters the solid at the current collector of a
    half-cell that oxidizes its couple, and leaves it at that of one that
    reduces it: the equations of the potentials, with only the current in
    them, are opposite."""
    marked = reference.interval(num_cells=4)
    residuals = []
    for oxidation in (True, False):
        domain = Domain.from_mesh("cell", marked.mesh)
        couple = RedoxCouple("V2", "V3", 0.0, 0.0, oxidation_on_discharge=oxidation)
        cell = reference.half_cell(domain, couple=couple)
        scheme = BDF(1)
        system = build_system(cell.model, substitutions=scheme.substitutions(cell.model))
        disc = discretize([system], DomainMaps({domain: marked}))
        scheme.set_step(1, 1.0, disc)
        # Without gradients, rate or change, only the currents are left in
        # the equations of the potentials
        disc.set({cell.current: 0.5})
        problem = disc[system]
        residuals.append([owned_residual(form) for form in problem.residual[:2]])
    # Each process may hold only one of the boundaries, so the checks are
    # over all processes, which all reach the same verdict
    comm = marked.mesh.comm
    for oxidizing, reducing in zip(*residuals, strict=True):
        largest = comm.allreduce(np.abs(oxidizing).max(initial=0.0), op=MPI.MAX)
        mismatch = comm.allreduce(np.abs(oxidizing + reducing).max(initial=0.0), op=MPI.MAX)
        assert largest > 0
        assert mismatch <= 1e-12 * largest


def owned_residual(form: dolfinx.fem.Form) -> np.ndarray:
    """A residual vector with its ghost contributions added to their owners,
    restricted to the entries this process owns."""
    vector = dolfinx.fem.assemble_vector(form)
    vector.scatter_reverse(dolfinx.la.InsertMode.add)
    size = vector.index_map.size_local * vector.block_size
    return vector.array[:size].copy()


def test_the_reservoir_names_ions_of_the_electrolyte(reference):
    domain = Domain("cell", "interval")
    with pytest.raises(ValueError, match="no ions"):
        RedoxHalfCell(
            domain,
            Electrolyte("electrolyte", domain, reference.IONS),
            {**reference.RESERVOIR, "Cl": 1.0},
            reference.COUPLE,
            reference.electrode(domain),
        )


def test_the_reacting_ions_need_a_reservoir(reference):
    """SO4 <-> HSO4 + e- conserves charge, but sulfate follows from
    electroneutrality, so it has no field to react."""
    domain = Domain("cell", "interval")
    with pytest.raises(ValueError, match="needs a reservoir"):
        reference.half_cell(
            domain,
            couple=reference.COUPLE.reconstruct(reduced="SO4", oxidized="HSO4"),
        )


@pytest.mark.parametrize("missing", [(), ("H", "SO4")], ids=["none", "two"])
def test_the_reservoir_lacks_exactly_one_ion(reference, missing):
    """One ion, and only one, follows from electroneutrality."""
    domain = Domain("cell", "interval")
    reservoir = {**reference.RESERVOIR, "SO4": 100.0}
    reservoir = {k: v for k, v in reservoir.items() if k not in missing}
    with pytest.raises(ValueError, match="all ions but one"):
        RedoxHalfCell(
            domain,
            Electrolyte("electrolyte", domain, reference.IONS),
            reservoir,
            reference.COUPLE,
            reference.electrode(domain),
        )


def test_existing_fields_are_used_as_given(reference):
    domain = Domain("cell", "interval")
    phi_s = Field("psi", domain, ("Lagrange", 1), unit=syu.volt)
    phi_l = Field("phi", domain, ("Lagrange", 1), unit=syu.volt)
    protons = Field("c_protons", domain, ("Lagrange", 1), unit=CONCENTRATION)
    cell = reference.half_cell(domain, phi_s=phi_s, phi_l=phi_l, concentrations={"H": protons})
    assert cell.phi_s is phi_s and cell.phi_l is phi_l
    assert cell.concentrations["H"] is protons
    assert cell.electrolyte["H"].field is protons
    assert cell.concentrations["V2"].name == "c_V2"


def test_a_resolved_collector_and_membrane_carry_no_currents(reference):
    """In a full cell the collector and the membrane are domains of their
    own, so the half-cell puts no currents on its boundary."""
    domain = Domain("cell", "interval")
    cell = reference.half_cell(domain, collector=None, membrane=None)
    names = [m.name for m in cell.model.components]
    assert not any("current" in name for name in names)
    with pytest.raises(ValueError, match="resolves them"):
        cell.voltage(None)
    with pytest.raises(ValueError, match="needs its markers"):
        reference.half_cell(domain, membrane=None, proton_flux="H")


def test_the_balanced_ion_is_checked_for_its_minimum(reference):
    """At rest the vanadium cell holds sulfate at the concentration that
    neutralizes the others, (2 c_V2 + 3 c_V3 + c_H - c_HSO4) / 2."""
    marked = reference.interval(num_cells=8)
    domain = Domain.from_mesh("cell", marked.mesh)
    cell = reference.half_cell(domain)
    inlet = cell.inlet_conditions("Membrane")
    disc = discretize([cell.model, *inlet], DomainMaps({domain: marked}))
    cell.initialize(disc)
    assert cell.electrolyte.balanced == "SO4"
    expected = (2 * 300.0 + 3 * 300.0 + 1000.0 - 1000.0) / 2
    assert cell.minimum_balanced_concentration(disc) == pytest.approx(expected)


def create_simulation(reference, marked, **options):
    """Create a one-dimensional half-cell at rest, and its simulation.

    Continuous concentrations take the reservoir values at the membrane as
    Dirichlet conditions, discontinuous ones as the inlet of their options.

    Args:
        reference: The fixtures of the examples.
        marked: The marked interval.
        options: More arguments of the half-cell.

    Returns:
        The cell, its discretization and its simulation.
    """
    domain = Domain.from_mesh("cell", marked.mesh)
    cell = reference.half_cell(domain, **options)
    conditions = cell.inlet_conditions("Membrane") if isinstance(cell, RedoxHalfCell) else []
    if cell.applied_voltage is not None:
        conditions += cell.potential_conditions()
    disc = discretize(
        [cell.model, *conditions],
        DomainMaps({domain: marked}),
        max_quadrature_degree=reference.QUADRATURE_DEGREE,
    )
    cell.initialize(disc)
    simulation = Simulation(
        disc,
        cell.model,
        conditions,
        clock=Clock(domain, dt=0.1),
        scheme=BDF(1),
        petsc_options={"snes_atol": 1e-8, "snes_rtol": 1e-12, "snes_stol": 1e-14},
    )
    return cell, disc, simulation


CELL_OPTIONS = {
    "continuous": {},
    "finite_volume": {"cls": FiniteVolumeHalfCell, "inlet": ("Membrane",)},
    "discontinuous": {"cls": DiscontinuousHalfCell, "inlet": ("Membrane",)},
}
"""The options of each discretization of the concentrations, in 1D."""


def create_supported_options(reference):
    """Create the options of a cell of V2+ and V3+ in a supporting electrolyte.

    Args:
        reference: The fixtures of the examples.

    Returns:
        The ions, their reservoir concentrations and the conductivity, the
        base liquid conductivity of RfbFoam's flow-through case.
    """
    names = (reference.COUPLE.reduced, reference.COUPLE.oxidized)
    return {
        "ions": [ion for ion in reference.IONS if ion.name in names],
        "reservoir": {name: reference.RESERVOIR[name] for name in names},
        "conductivity": 34.84,
    }


@pytest.mark.parametrize("supported", [False, True], ids=["dilute", "supported"])
@pytest.mark.parametrize("discretization", CELL_OPTIONS)
def test_potentiostatic_and_galvanostatic_cells_agree(reference, discretization, supported):
    """A step at an applied voltage above the equilibrium potential passes a
    current, positive on discharge. A step at that current gives back the
    voltage and the concentrations, as the potentiostatic solution solves
    the galvanostatic equations too. This holds for a dilute electrolyte
    and for one with an excess of supporting electrolyte."""
    options = dict(CELL_OPTIONS[discretization])
    if supported:
        options.update(create_supported_options(reference))
    marked = reference.interval(num_cells=20)
    cell, disc, simulation = create_simulation(reference, marked, **options)
    voltage = cell.equilibrium_potential(disc) + 0.05
    potentiostatic, disc_p, simulation_p = create_simulation(
        reference, marked, applied_voltage=voltage, **options
    )
    simulation_p.run(num_steps=1)
    current = potentiostatic.current_density(disc_p)
    assert current > 0
    assert potentiostatic.voltage(disc_p) == pytest.approx(voltage, rel=1e-12)

    disc.set({cell.current: current})
    simulation.run(num_steps=1)
    # To Newton's tolerance
    assert cell.voltage(disc) == pytest.approx(voltage, abs=1e-6)
    assert cell.current_density(disc) == pytest.approx(current, rel=1e-8)
    for ion, c in cell.concentrations.items():
        np.testing.assert_allclose(
            disc.function(c).x.array,
            disc_p.function(potentiostatic.concentrations[ion]).x.array,
            rtol=1e-9,
        )


def test_potentiostatic_errors(reference):
    line = Domain("cell", "interval")
    with pytest.raises(ValueError, match="no potential conditions"):
        reference.half_cell(line).potential_conditions()
    with pytest.raises(ValueError, match="markers of the current collector"):
        reference.half_cell(line, collector=None, applied_voltage=0.1)
    with pytest.raises(ValueError, match="no given current for the protons"):
        reference.half_cell(line, proton_flux="H", applied_voltage=0.1)
    with pytest.raises(ValueError, match="so its current is not given"):
        reference.half_cell(line, current=Parameter("j", line), applied_voltage=0.1)
    cell = reference.half_cell(line, applied_voltage=0.1)
    names = {c.name for c in cell.model.components}
    assert "cell_collector_current" not in names
    assert "cell_membrane_current" not in names
    reference.assert_consistent(cell.model)
    with pytest.raises(ValueError, match="no given currents"):
        cell.balance_currents(None)


def test_a_supported_half_cell(reference):
    """In a supported electrolyte, the cell transports V2+ and V3+: every ion
    has a reservoir concentration, the units are consistent, and no ion
    follows from electroneutrality."""
    line = Domain("cell", "interval")
    options = create_supported_options(reference)
    cell = reference.half_cell(line, **options)
    assert isinstance(cell.electrolyte, SupportedElectrolyte)
    assert set(cell.concentrations) == {"V2", "V3"}
    reference.assert_consistent(cell.model)
    with pytest.raises(ValueError, match="no ion given by electroneutrality"):
        cell.minimum_balanced_concentration(None)
    lacking = {**options, "reservoir": {"V2": 300.0}}
    with pytest.raises(ValueError, match="must give the concentrations of all ions"):
        reference.half_cell(line, **lacking)
    # The diffusion of the ions carries no charge, so the charge has no
    # facet terms of it
    cell = reference.half_cell(line, cls=DiscontinuousHalfCell, inlet=("Membrane",), **options)
    names = {c.name for c in cell.model.components}
    assert "cell_electrolyte_facets" not in names
    reference.assert_consistent(cell.model)
