# The full cell

A {py:class}`full cell <rfbnics.cells.FullCell>` joins a negative and a
positive {doc}`half-cell <half_cell>` through a membrane {footcite}`Shah2008`.
Its current collectors conduct by Ohm's law. Its electrolytes flow from their
tanks through the electrodes and back.

## The membrane conducts protons and lets water through

The membrane is a
{py:class}`proton-exchange membrane <sumfem.electrochemistry.ProtonExchangeMembrane>`
saturated with water. Protons neutralize its fixed charges, of concentration
$c_f$, and are its only mobile ions. The membrane is therefore
an Ohmic conductor, and its water, of concentration $c_w$, diffuses and
flows:

```{math}
:label: proton-exchange-membrane

\begin{aligned}
  -\nabla \cdot (\kappa_m \nabla \phi_l) &= 0, \\
  \kappa_m &= \frac{F^2}{R T} D_\text{H} c_f, \\
  \frac{\partial c_w}{\partial t}
    + \nabla \cdot (-D_w \nabla c_w + \mathbf{v} c_w) &= 0,
\end{aligned}
```

with the diffusivities $D_\text{H}$ of the protons and $D_w$ of the water in
the membrane. The protons drag the water with them, so Schlögl's velocity of
the water has an electro-osmotic part besides the pressure-driven one:

```{math}
:label: schloegl-velocity

\begin{aligned}
  \mathbf{v} &= -\frac{k_\phi}{\mu} F c_f \nabla \phi_l
    - \frac{k_p}{\mu} \nabla p, \\
  \nabla \cdot \mathbf{v} &= 0,
\end{aligned}
```

with the electrokinetic and hydraulic permeabilities $k_\phi$ and $k_p$ and
the viscosity $\mu$ of water. The potential, the water and the pressure are
continuous across the faces of the membrane. At each face, the protons of the
electrode carry the whole current $\mathbf{i}_m$ of the membrane, and every
other ion has no flux:

```{math}
:label: membrane-proton-flux

\begin{aligned}
  \mathbf{N}_\text{H} \cdot \mathbf{n}
    &= \frac{\mathbf{i}_m \cdot \mathbf{n}}{z_\text{H} F},
\end{aligned}
```

with the normal $\mathbf{n}$ out of the electrode.

## The electrolytes flow from their tanks through the electrodes

In the {py:class}`flow <rfbnics.cells.FlowSpec>` of a full cell, the
electrolyte of each side enters its electrode at the inlet with the
superficial velocity $v_\text{in}$ and the concentrations $c_k^\text{in}$ of
its tank. It leaves at the outlet, held at the pressure $p_\text{out}$, with
the flow:

```{math}
:label: full-cell-flow

\begin{aligned}
  -\mathbf{u} \cdot \mathbf{n} &= v_\text{in}
    && \text{at the inlet}, \\
  -\mathbf{N}_k \cdot \mathbf{n} &= v_\text{in} c_k^\text{in}
    && \text{at the inlet}, \\
  p &= p_\text{out}
    && \text{at the outlet}, \\
  (\mathbf{N}_k - \mathbf{u} c_k) \cdot \mathbf{n} &= 0
    && \text{at the outlet}.
\end{aligned}
```

Here $\mathbf{u}$ is the {ref}`superficial velocity <superficial-velocity>` of
the electrode, and $\mathbf{N}_k$ the Nernst-Planck flux of each ion,
{eq}`nernst-planck-flux`. The inlet holds the flux of the ions, rather than
their concentration as Shah et al. do {footcite}`Shah2008`, so that the full
cell takes in exactly what its tank gives.

## The tanks mix what the electrodes return

Each {py:meth}`tank <rfbnics.cells.FullCell.update_tanks>`, of volume $V$,
mixes what the outlet of its electrode returns. Its balance is eq. 33 of Shah
et al. {footcite}`Shah2008`, written with the fluxes of the outlet and the
inlet:

```{math}
:label: full-cell-tank

\begin{aligned}
  V \frac{\mathrm{d} c_k^\text{in}}{\mathrm{d} t}
    &= \int_\text{outlet} \mathbf{u} \cdot \mathbf{n}\, c_k \,\mathrm{d}s
    - v_\text{in} \int_\text{inlet} c_k^\text{in} \,\mathrm{d}s.
\end{aligned}
```

Here $c_k$ is the concentration of ion $k$ in the electrode, and
$c_k^\text{in}$ that of the tank.

## References

```{footbibliography}
```
