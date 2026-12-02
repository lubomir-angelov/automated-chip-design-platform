---
name: pdk-layout
description: Use for silicon photonics PDK integration, layer maps, cross-sections, parametric cells, component libraries, GDS layout generation, and DRC/LVS or foundry-rule checks.
---

1. Treat the PDK as the source of truth for layers, cross-sections, design rules, and approved components. Read layer numbers, datatypes, widths, and spacings from the PDK or the project's layer map instead of restating them. Record the PDK name and version with every generated layout.
2. Keep geometry in the units the layout tool and PDK declare, usually µm with a fixed database grid. Name values with units, e.g. `width_um`, `gap_nm`. Snap ports and vertices to the grid deliberately and check that waveguide ports connect with matching width, cross-section, and orientation.
3. Keep parametric cells deterministic: the same parameters must give the same cell name and geometry. Validate parameters against PDK limits at the cell boundary and raise a diagnostic naming the parameter, value, and rule. Keep component definition, routing, and GDS export as separate steps.
4. Run the project's DRC, connectivity, or LVS checks on any changed cell or routing. Report violations by rule, layer, and location. Distinguish a rule violation from a check that did not run and from a waiver the foundry accepted.
5. Treat foundry PDK files, design rules, and unreleased layouts as confidential under their NDA. Keep them out of version control, logs, fixtures, and reports unless the project already distributes them. Use a small synthetic or open-PDK cell for tests.
