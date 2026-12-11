## 9. From the psgw inventory to a plan

How the inventory's content lands in this design, so that the translation tasks have a map.

**Scenarios the document needs.**

| scenario | what it is | serves |
|---|---|---|
| `rm` | random mating, unlinked genome, independent founders, `y = A + E` with every site causal and `alpha = -1`, four generations (so second cousins exist), monogamous | sections 1 and 2 (results R1-R5, R8-R18, R21, R29-R47) |
| `rm_multimate` | the same with several mating rounds | half and step relations, mating distances, `Max-MRCAs` |
| `am_from_rm` | two random-mating generations, then primary assortative mating on `y` | section 3 (R48-R62); as defined today, `t = 0` is the first assortatively mated generation. The document's `t = 0` is the founders (D-0057, V16), so its assortative scenario should start assortment at the first mating, with no burn-in, using `generation_origin` `{generation: 0}`; the burn-in form stays as a variant |
| `rm` and `am_from_rm` with the founder count on an axis | sweeps | `Large-Ne`, `Constant-freq`, `Unrelated-mates`, `Many-variants` (with site count and effect distribution on axes) |
| `rm_linked` | a linked map | a violation study for `Independent-assortment` |
| `rm` with a `traits` replicate level | many effect draws on fixed genomes | R35-R40, the effect-size assumptions |
| figure pedigrees | `fig:step-sib`, `fig:path-example`, `fig:ibd-cousins`, `fig:fractional-degree`, `fig:double-half-cousins` | the `pedigree` method (R6, R7, R22-R28) |
| path models | mates at `t = 0`, parent and offspring, one-generation allele motif | the `symbolic` method |

**The boxes.** Each of the 34 boxes becomes one entry, with the checks the inventory's Part 2
proposes: a structural predicate for the 27 that are structural first, a derived check for the
22 with a measurable side, a sweep for the 6 with a sensitivity side. The 13 unstated
assumptions (I1-I13) become `implicit` entries anchored by a quote; whether they also become
boxes in the document is the user's choice and changes nothing here.

**The results.** Each of the 64 becomes a claim with the methods the inventory assigns
(simulation 44, pedigree 11, self 7, symbolic 1, qualitative 1, plus the symbolic leg of
section 7). The 41 definition labels are listed under `definitions:` in `claims.yaml` so the
sync tool counts them as covered.

**The gaps.** What psgs cannot compute yet, and where it goes:

| inventory gap | becomes | task |
|---|---|---|
| G1 fixed-frequency standardization and GRM | variables `x_std`, `A` at the reference frequency; `records` kind `grm` with `freq: reference` | Q2 |
| G2 realized IBD probability, `N_e`, mean `f` | functions `N_e`, variable `f_site` | Q3 |
| G3 MRCA machinery | pair variable `n_mrca`, function `max_mrcas_violations` | Q4 |
| G4 the value `e`; G5 cross-value pair statistics | variable `e`; pair statistics take two different variables | Q1 |
| G6 several mating chains, `d_mu` | relation path enumeration, pair variable `d_mu` | Q4 |
| G7 allele-level accessors in psgw's coding | variables `T_m`, `T_p`, `x_perp_m`, `x_perp_p`, `Theta_uv` | Q3 |
| G8 possible transmission chains and coalescence paths | exact pedigree mode: `n_cpaths`, `cpath_length` | Q4 |
| G9 IBD with a later baseline generation | option `baseline=` on IBD variables | Q3 |
| G10 disequilibrium coefficients, `gamma` | variables `h_m`, `h_p`; reduced `D` forms; `gamma` | Q2 |
| G11 redrawing founders or effects on fixed history | the `traits` node with an effect-draw key; founder redraw as a population option `transmissions_from:` | Q5 |
| G12 genome-wide mean LD score | function `mean_ld_score` | Q2 |
| G13 structural predicates | section 4.2 | C3 |
| G14 ensembles over replicates | replicate levels (sections 2.3, 6.3) and the judge | C5, S2 |
| G15 simulation on designed pedigrees | a population option `pedigree:` giving matings explicitly (`Population.from_pedigree`, done). A designed pedigree is a handful of people, so a scenario built on one repeats it as many disjoint copies (`copies:`) and statistics are taken over the copies by the person's place in the design (`by=role`, `where=role == ...`) | Q5 |
| G16 psgs cites v1 labels | `theory/` docstrings re-pointed; v1-only results stay unclaimed until v2 contains them | C8 |
