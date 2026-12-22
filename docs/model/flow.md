# Flow of the electrolyte through the electrode

The flow gives the superficial velocity $\mathbf{u}$ that carries the ions,
{eq}`nernst-planck-flux`. In a felt fed by channels, the flow in the felt is
{py:class}`Darcy-Brinkman-Forchheimer flow <rfbnics.models.ChannelFeltForchheimerFlow>`.
A full cell takes {py:class}`Darcy flow <rfbnics.models.DarcyFlow>` by default,
its limit for slow flow through a fine felt. With a constant density and
viscosity of the electrolyte, the flow depends neither on the concentrations
nor on the potentials. The half-cell therefore takes $\mathbf{u}$ as given, and
the flow can be solved first.

## Darcy-Brinkman-Forchheimer flow adds the drag of the fibers to Navier-Stokes flow

The electrolyte is an incompressible Newtonian fluid, of the density $\rho$ and
the viscosity $\mu$ of the {doc}`electrolyte <electrolyte>`. It flows steadily
through the pores of a felt of uniform porosity $\varepsilon$ and permeability
$K$, in m². Averaged over a volume of pores, its velocity $\mathbf{u}_p$, in
m/s, and its pressure $p$, in Pa, follow the Navier-Stokes equations with the
drag of the fibers {footcite}`Yoon2025`:

```{math}
:label: darcy-brinkman-forchheimer-pores

\begin{aligned}
  \rho (\mathbf{u}_p \cdot \nabla) \mathbf{u}_p
    &= -\nabla p + \mu \Delta \mathbf{u}_p
    - \varepsilon \frac{\mu}{K} \mathbf{u}_p
    - \varepsilon^2 \rho \beta |\mathbf{u}_p| \mathbf{u}_p, \\
  \nabla \cdot \mathbf{u}_p &= 0.
\end{aligned}
```

The second equation is the conservation of mass, $\nabla \cdot (\varepsilon
\mathbf{u}_p) = 0$, for a uniform porosity. The third term on the right-hand
side of the first equation is Darcy's drag, linear in the velocity. The fourth
is Forchheimer's inertial drag, with the coefficient $\beta$ in 1/m, from which
Yoon and Mallikarjunaiah's dimensionless coefficient is $c_F = \beta \sqrt{K}$
{footcite}`Yoon2025`. Its exponent of the speed is one here, as in
{py:class}`ForchheimerDrag <sumfem.models.ForchheimerDrag>`.

(superficial-velocity)=
The transport of the ions takes the superficial velocity $\mathbf{u} =
\varepsilon \mathbf{u}_p$, the flow rate per area of the felt. Inserting it
into {eq}`darcy-brinkman-forchheimer-pores` gives the flow of the superficial
velocity:

```{math}
:label: darcy-brinkman-forchheimer

\begin{aligned}
  \frac{\rho}{\varepsilon^2} (\mathbf{u} \cdot \nabla) \mathbf{u}
    &= -\nabla p + \frac{\mu}{\varepsilon} \Delta \mathbf{u}
    - \frac{\mu}{K} \mathbf{u} - \rho \beta |\mathbf{u}| \mathbf{u}, \\
  \nabla \cdot \mathbf{u} &= 0.
\end{aligned}
```

{py:class}`BrinkmanForchheimer <sumfem.models.BrinkmanForchheimer>` solves
{eq}`darcy-brinkman-forchheimer`, with the viscous term written as the
divergence of the symmetric gradient, which equals $\mu / \varepsilon \,
\Delta \mathbf{u}$ for a velocity without divergence. In the channels,
$\varepsilon = 1$ and the drag vanishes: the flow is Navier-Stokes flow.

The flow takes the inlet velocity $\mathbf{u}_\text{in}$, no slip on the walls,
the current collector and the membrane, and no stress at the outlet:

```{math}
:label: darcy-brinkman-forchheimer-boundary

\begin{aligned}
  \mathbf{u} &= \mathbf{u}_\text{in}
    && \text{at the inlet}, \\
  \mathbf{u} &= \mathbf{0}
    && \text{on the walls, the collector and the membrane}, \\
  \left( \frac{\mu}{\varepsilon} \left( \nabla \mathbf{u}
    + \nabla \mathbf{u}^T \right) - p \mathbf{I} \right) \mathbf{n}
    &= \mathbf{0}
    && \text{at the outlet}.
\end{aligned}
```

## Four dimensionless numbers compare the terms of the flow

A velocity scale $U$ and a length scale $L$ over which the velocity changes,
e.g. the thickness of the felt, give four dimensionless numbers: the Reynolds
number of the superficial velocity, the Darcy number, the Reynolds number of
the permeability and the Forchheimer coefficient,

```{math}
:label: darcy-brinkman-forchheimer-numbers

\begin{aligned}
  \mathrm{Re}_D &= \frac{\rho U L}{\mu}, \\
  \mathrm{Da} &= \frac{K}{L^2}, \\
  \mathrm{Re}_K &= \mathrm{Re}_D \mathrm{Da} = \frac{\rho U K}{\mu L}, \\
  c_F &= \beta \sqrt{K}.
\end{aligned}
```

We scale the flow with the inertia of the pores:

```{math}
:label: darcy-brinkman-forchheimer-scales

\begin{aligned}
  \mathbf{u}^* &= \frac{\mathbf{u}}{U}, \\
  \mathbf{x}^* &= \frac{\mathbf{x}}{L}, \\
  p^* &= \frac{\varepsilon^2 p}{\rho U^2}.
\end{aligned}
```

Dividing the momentum balance of {eq}`darcy-brinkman-forchheimer` by
$\rho U^2 / (\varepsilon^2 L)$ gives

```{math}
:label: darcy-brinkman-forchheimer-dimensionless

\begin{aligned}
  (\mathbf{u}^* \cdot \nabla^*) \mathbf{u}^*
    &= -\nabla^* p^* + \frac{\varepsilon}{\mathrm{Re}_D} \Delta^* \mathbf{u}^*
    - \frac{\varepsilon^2}{\mathrm{Re}_K} \mathbf{u}^*
    - \frac{\varepsilon^2 c_F}{\sqrt{\mathrm{Da}}} |\mathbf{u}^*| \mathbf{u}^*, \\
  \nabla^* \cdot \mathbf{u}^* &= 0.
\end{aligned}
```

## Darcy flow is the limit of slow flow through a fine felt

The coefficients of {eq}`darcy-brinkman-forchheimer-dimensionless` compare
each term with Darcy's drag. The Brinkman term, the inertia and the
Forchheimer drag stand to Darcy's drag as

```{math}
:label: darcy-limit-ratios

\begin{aligned}
  \frac{\text{Brinkman}}{\text{Darcy}} &= \frac{\mathrm{Da}}{\varepsilon}, \\
  \frac{\text{inertia}}{\text{Darcy}} &= \frac{\mathrm{Re}_K}{\varepsilon^2}, \\
  \frac{\text{Forchheimer}}{\text{Darcy}} &= c_F \mathrm{Re}_D \sqrt{\mathrm{Da}}
    = \frac{\rho \beta U K}{\mu}.
\end{aligned}
```

The last ratio of {eq}`darcy-limit-ratios` does not depend on the length
scale. When all three ratios are small, Darcy's drag balances the pressure
gradient alone, and {eq}`darcy-brinkman-forchheimer` reduces to Darcy flow:

```{math}
:label: darcy-flow

\begin{aligned}
  \mathbf{u} &= -\frac{K}{\mu} \nabla p, \\
  -\nabla \cdot \left( \frac{K}{\mu} \nabla p \right) &= 0.
\end{aligned}
```

Darcy flow is an equation for the pressure alone, which
{py:class}`Darcy <sumfem.models.Darcy>` solves. It takes one condition on each
boundary: the inflow $-\mathbf{u} \cdot \mathbf{n}$ at an inlet, the pressure
at an outlet, and no flow through a wall, along which the electrolyte slips. A
full cell holds the inflow and the outlet pressure of {eq}`full-cell-flow`.
The Brinkman term of {eq}`darcy-brinkman-forchheimer` brings back the no-slip
condition in a layer of thickness $\sqrt{K / \varepsilon}$ along the walls,
which Darcy flow leaves out. Where a felt meets an open channel, the velocity
is continuous across the interface, and the flow needs the Brinkman term.

## The fibers set the permeability and the Forchheimer coefficient

The fibers of the felt, a
{py:class}`fibrous medium <sumfem.models.FibrousMedium>`, set its resistance to
flow. The Kozeny-Carman relation estimates the permeability from the fiber
diameter $d$ and an empirical constant $k_\text{KC}$:

```{math}
:label: kozeny-carman

\begin{aligned}
  K &= \frac{d^2 \varepsilon^3}{k_\text{KC} (1 - \varepsilon)^2}.
\end{aligned}
```

{py:func}`Ergun's relation <sumfem.models.ergun_coefficient>` for packed beds
of spheres estimates the Forchheimer coefficient from a pore length $L_p$
{footcite}`Ergun1949`:

```{math}
:label: ergun-coefficient

\begin{aligned}
  \beta &= \frac{1.75 (1 - \varepsilon)}{L_p \varepsilon^3}.
\end{aligned}
```

For a felt, both relations are estimates only. Fits to measured pressure drops
give the permeability and the Forchheimer coefficient of a given electrode.

## References

```{footbibliography}
```
