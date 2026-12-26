# Ions, electrolytes and their transport

A redox flow battery stores its charge in the ions of its electrolytes. This
page defines an ion and an electrolyte, the transport of the ions, and the
current that they carry. The {doc}`half-cell <half_cell>` and the
{doc}`full cell <full_cell>` build on these laws.

## Ions and electrolytes

We model the electrolyte as a dilute solution of ions, assuming they exert no forces on each other.

```{admonition} Definition
:class: note

An {py:class}`ion <sumfem.electrochemistry.Ion>` $k$ has

- a charge number $z_k$, without unit;
- a diffusivity $D_k$ in free electrolyte, in m²/s;
- a concentration $c_k$, in mol/m³.
```

```{admonition} Definition
:class: note

An {py:class}`electrolyte <sumfem.electrochemistry.Electrolyte>` has

- its ions $k$;
- a temperature $T$, in K;
- a density $\rho$, in kg/m³;
- a dynamic viscosity $\mu$, in Pa s;
- Faraday's constant $F$, in C/mol, and the gas constant $R$, in J/(mol K).
```

## Each ion diffuses, migrates and flows with the electrolyte

The Nernst-Planck flux of ion $k$, in mol/(m² s), sums its diffusion, its
migration in the electric field of the electrolyte potential $\phi_l$, and its
advection with the {ref}`superficial velocity <superficial-velocity>`
$\mathbf{u}$:

```{math}
:label: nernst-planck-flux

\begin{aligned}
  \mathbf{N}_k &= -f D_k \nabla c_k
    - \frac{z_k F}{R T} f D_k c_k \nabla \phi_l + \mathbf{u} c_k.
\end{aligned}
```

The factor $f$ corrects every diffusivity for the pores. It is
{py:attr}`Bruggeman's factor <sumfem.electrochemistry.Region.transport>` of the
porosity $\varepsilon$, with the exponent $b$ of the electrode:

```{math}
:label: bruggeman-factor

\begin{aligned}
  f &= \varepsilon^b.
\end{aligned}
```

In free electrolyte, $\varepsilon = 1$ and $f = 1$.

Each ion is stored in the pores and conserved:

```{math}
:label: nernst-planck-balance

\begin{aligned}
  \varepsilon \frac{\partial c_k}{\partial t} + \nabla \cdot \mathbf{N}_k &= 0.
\end{aligned}
```

In a porous electrode, the reaction of the couple adds a source to this
balance, see the {doc}`half-cell <half_cell>`.

## The ions carry the current of the electrolyte

The current density of the electrolyte, in A/m², is the charge that the fluxes
of the ions carry:

```{math}
:label: ion-current

\begin{aligned}
  \mathbf{i}_l &= F \sum_k z_k \mathbf{N}_k.
\end{aligned}
```

Inserting the fluxes {eq}`nernst-planck-flux` into {eq}`ion-current` gives the
sums of diffusion, migration and advection:

```{math}
:label: ion-current-expanded

\begin{aligned}
  \mathbf{i}_l &= -F \sum_k z_k f D_k \nabla c_k
    - \frac{F^2}{R T} \sum_k z_k^2 f D_k c_k \nabla \phi_l
    + F \mathbf{u} \sum_k z_k c_k.
\end{aligned}
```

The solution is electroneutral:

```{math}
:label: electroneutrality

\begin{aligned}
  \sum_k z_k c_k &= 0.
\end{aligned}
```

By {eq}`electroneutrality`, the advective sum of {eq}`ion-current-expanded`
vanishes, and diffusion and migration remain:

```{math}
:label: electrolyte-current

\begin{aligned}
  \mathbf{i}_l &= -\kappa \nabla \phi_l - F \sum_k z_k f D_k \nabla c_k.
\end{aligned}
```

The migration sum of {eq}`ion-current-expanded` defines the ionic
conductivity, in S/m:

```{math}
:label: ionic-conductivity

\begin{aligned}
  \kappa &= \frac{F^2}{R T} \sum_k z_k^2 f D_k c_k.
\end{aligned}
```

```{admonition} Electroneutrality can replace the balance of one ion
:class: note

Every ion has a balance, {eq}`nernst-planck-balance`. A half-cell may instead
take the concentration of one ion, the balanced ion, from
{eq}`electroneutrality`. Its balance then still holds, as the charge equation
and the balances of the other ions imply it, see
{eq}`redox-half-cell-charge-sum`.
```

## An excess of supporting electrolyte carries the current

An {py:class}`excess of supporting electrolyte <sumfem.electrochemistry.SupportedElectrolyte>`,
e.g. an acid, conducts far better than the ions of the couple and carries
nearly all of the current. In the limit, the ions of the couple no longer
migrate, and the flux {eq}`nernst-planck-flux` loses its migration term:

```{math}
:label: supported-flux

\begin{aligned}
  \mathbf{N}_k &= -f D_k \nabla c_k + \mathbf{u} c_k.
\end{aligned}
```

The current of the electrolyte then follows Ohm's law, with the conductivity
$\kappa$ of the solution in free electrolyte, in S/m, which the supporting ions
set:

```{math}
:label: supported-current

\begin{aligned}
  \mathbf{i}_l &= -f \kappa \nabla \phi_l.
\end{aligned}
```

The factor $f$ of {eq}`bruggeman-factor` corrects the conductivity for the
pores, as in {eq}`ionic-conductivity`. The supporting ions keep the solution
neutral, so every ion of the couple has a balance, and none follows from
{eq}`electroneutrality`.
