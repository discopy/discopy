import Lean
import DisCoLean.Monoidal.Rewrite
import DisCoLean.Statements

/-!
Fail unless every theorem of `DisCoLean.Statements`, its submodules and
`DisCoLean.Monoidal.Rewrite` rests on nothing but `propext`,
`Quot.sound` and `Classical.choice`: `sorry` is the axiom `sorryAx` and each
`native_decide` an axiom of its own. Run it with `lake env lean Audit.lean`.
-/

open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let modules := env.header.moduleNames.zipIdx.filterMap fun (name, index) =>
    if (`DisCoLean.Statements).isPrefixOf name || name == `DisCoLean.Monoidal.Rewrite
    then some index else none
  let allowed := [``propext, ``Quot.sound, ``Classical.choice]
  let mut audited := #[]
  for (name, info) in env.constants.map₁.toList do
    let stated := (env.getModuleIdxFor? name).any (modules.contains ·.toNat)
    if stated && info matches .thmInfo _ then
      for used in ← collectAxioms name do
        unless allowed.contains used do
          throwError "{name} depends on the axiom {used}"
      audited := audited.push name
  for root in [`DisCoLean.Statements, `DisCoLean.Monoidal.Rewrite] do
    unless audited.any (fun name => root.isPrefixOf name) do
      throwError "{root} has no audited theorem"
  logInfo m!"{audited.size} theorems audited: {audited.qsort Name.lt}"
