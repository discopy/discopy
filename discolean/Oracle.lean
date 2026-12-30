import Lean.Data.Json
import DisCoLean.Monoidal.Oracle

/-!
Run the monoidal model on one JSON case per line. See
`DisCoLean/Monoidal/Oracle.lean` for the diagram operations.
-/

open Lean

def answer (line : String) : Except String Json := do
  let case ← Json.parse line
  let op ← case.getObjValAs? String "op"
  DisCoLean.Monoidal.answer op case

partial def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let rec loop : IO UInt32 := do
    let line ← stdin.getLine
    if line.isEmpty then return 0
    match answer line with
    | .ok json => stdout.putStrLn json.compress; loop
    | .error message => IO.eprintln s!"{message}: {line}"; return 1
  loop
