# Copyright 2019-2026 the ProGraML authors.
#
# Contact Chris Cummins <chrisc.101@gmail.com>.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import pytest

import programl as pg
from programl.ir.futhark.futhark import find_futhark
from programl.proto import Edge, Node
from tests.test_main import main

# Source (non-wheel) builds don't bundle the compiler, so skip these tests
# rather than fail outright when it isn't on PATH either.
pytestmark = pytest.mark.skipif(
    find_futhark() is None, reason="futhark compiler not bundled or on PATH"
)

FACT = """
def fact (n: i32): i32 = reduce (*) 1 (1...n)

def main (n: i32): i32 = fact n
"""


def test_from_invalid_futhark():
    with pytest.raises(pg.GraphCreationError):
        pg.from_futhark("this is not valid futhark syntax !!!")


def test_fact_input():
    graph = pg.from_futhark(FACT)
    assert isinstance(graph, pg.ProgramGraph)


def test_fact_has_entry_function():
    graph = pg.from_futhark(FACT)
    assert "entry_main" in {f.name for f in graph.function}


def test_fact_contains_redomap_instruction():
    """`reduce` lowers to a `redomap` SOAC at the --standard IR stage."""
    graph = pg.from_futhark(FACT)
    instruction_texts = {
        n.text for n in graph.node if n.type == Node.INSTRUCTION
    }
    assert "redomap" in instruction_texts


def test_fact_redomap_has_call_edges_to_lambdas():
    """The redomap SOAC's map/reduce operators become their own functions."""
    graph = pg.from_futhark(FACT)
    redomap_index = next(
        i for i, n in enumerate(graph.node) if n.type == Node.INSTRUCTION and n.text == "redomap"
    )
    call_targets = {
        e.target for e in graph.edge if e.flow == Edge.CALL and e.source == redomap_index
    }
    assert len(call_targets) == 2


def test_fact_graph_round_trips_through_serialization():
    graph = pg.from_futhark(FACT)
    also_graph = pg.ProgramGraph()
    also_graph.ParseFromString(graph.SerializeToString())
    assert also_graph == graph


def test_if_else_produces_diamond_control_flow():
    graph = pg.from_futhark(
        """
        def clamp (n: i32): i32 = if n > 10 then 10 else n
        def main (n: i32): i32 = clamp n
        """
    )
    instruction_texts = {n.text for n in graph.node if n.type == Node.INSTRUCTION}
    assert {"if", "then", "else", "endif"} <= instruction_texts


def test_for_loop_produces_back_edge():
    graph = pg.from_futhark(
        """
        def sumto (n: i32): i32 = loop acc = 0 for i < n do acc + i
        def main (n: i32): i32 = sumto n
        """
    )
    loop_index = next(
        i for i, n in enumerate(graph.node) if n.type == Node.INSTRUCTION and n.text == "loop"
    )
    # The loop instruction is both a successor (entering the body) and a
    # predecessor (the back edge from the last body instruction).
    incoming_control = [e for e in graph.edge if e.flow == Edge.CONTROL and e.target == loop_index]
    assert len(incoming_control) == 2


def test_derived_array_size_and_reshape():
    """Regression test for two Core IR constructs used by `tabulate_2d`.

    `--standard` inlining can introduce statements that bind an
    existentially-derived size to a name like `d<{(+) n 1}>_10250` (see
    `ir_parser.tokenize`), and `flatten`/`unflatten`-style code lowers to a
    `reshape`/`rearrange` call whose non-array arguments are bare `(...)`/
    `[...]` shape metadata (see `ir_parser.RawGroup`).
    """
    graph = pg.from_futhark(
        """
        module float_type = f32
        type t = float_type.t

        let pi: t = 3.14159265358979323846

        let matrix_size (interlines: i64): i64 = interlines * 8 + 8

        let get_matrix (interlines: i64): [][]t =
          let n = matrix_size interlines
          in tabulate_2d (n + 1) (n + 1) (\\_ _ -> 0.0)

        let jacobi_iteration [m] (h: t) (matrix: [m][m]t): [m][m]t =
          let n = m - 1
          let pih = pi * h
          let fpisin = 0.25 * 2.0 * pi * pi * h * h
          in tabulate_2d m m
               (\\i j ->
                  if i == 0 || i == n || j == 0 || j == n
                  then matrix[i][j]
                  else let star = 0.25 * (matrix[i - 1][j] + matrix[i][j - 1] +
                                           matrix[i][j + 1] + matrix[i + 1][j])
                       in star + fpisin * float_type.sin (pih * float_type.i64 i) * float_type.sin (pih * float_type.i64 j))

        let get_residuum [m] (old: [m][m]t) (new: [m][m]t): t =
          map2 (\\row_old row_new -> map2 (\\a b -> float_type.abs (a - b)) row_old row_new) old new
          |> flatten
          |> float_type.maximum

        let main (interlines: i64): t =
          let n = matrix_size interlines
          let h = 1.0 / float_type.i64 n
          let m0 = get_matrix interlines
          let m1 = jacobi_iteration h m0
          in get_residuum m0 m1
        """
    )
    assert isinstance(graph, pg.ProgramGraph)
    assert "entry_main" in {f.name for f in graph.function}


def test_looped_jacobi_iteration():
    """Regression test for three more Core IR constructs triggered once the
    iteration count becomes a runtime `loop` (as opposed to a single call),
    which makes the compiler infer uniqueness/aliasing for the looped array:

    * A return type carrying an aliasing annotation, e.g. `f32#([2], [0])`
      (see `ir_parser._parse_type`).
    * Multi-dimensional indexing written as a single bracket pair with
      comma-separated indices, e.g. `matrix[i, j]` (see the `index` case in
      `ir_parser._parse_operand`).
    * A `replicate` call whose shape argument is several adjacent `[...]`
      groups, e.g. `replicate([n][n], 0.0f32)` (see `ir_parser.RawGroup`).
    """
    graph = pg.from_futhark(
        """
        module float_type = f32
        type t = float_type.t

        let pi: t = 3.14159265358979323846

        let matrix_size (interlines: i64): i64 = interlines * 8 + 8

        let get_matrix (interlines: i64): [][]t =
          let n = matrix_size interlines
          in tabulate_2d (n + 1) (n + 1) (\\_ _ -> 0.0)

        let jacobi_iteration [m] (h: t) (matrix: [m][m]t): [m][m]t =
          let n = m - 1
          let pih = pi * h
          let fpisin = 0.25 * 2.0 * pi * pi * h * h
          in tabulate_2d m m
               (\\i j ->
                  if i == 0 || i == n || j == 0 || j == n
                  then matrix[i][j]
                  else let star = 0.25 * (matrix[i - 1][j] + matrix[i][j - 1] +
                                           matrix[i][j + 1] + matrix[i + 1][j])
                       in star + fpisin * float_type.sin (pih * float_type.i64 i) * float_type.sin (pih * float_type.i64 j))

        let get_residuum [m] (old: [m][m]t) (new: [m][m]t): t =
          map2 (\\row_old row_new -> map2 (\\a b -> float_type.abs (a - b)) row_old row_new) old new
          |> flatten
          |> float_type.maximum

        let main (interlines: i64) (num_iterations: i64): t =
          assert (interlines >= 0)
          assert (num_iterations >= 1)
          let n = matrix_size interlines
          let h = 1.0 / float_type.i64 n
          let m0 = get_matrix interlines
          let (old, new) =
            loop (_old, new) = (m0, jacobi_iteration h m0)
            for _i < num_iterations - 1 do
              (new, jacobi_iteration h new)
          in get_residuum old new
        """
    )
    assert isinstance(graph, pg.ProgramGraph)
    assert "entry_main" in {f.name for f in graph.function}


INNER_PROD = """
def dotprod A B = f64.sum (map2 (*) A B)

let main [n] (a: [n]f64) (b: [n]f64) = dotprod a b
"""


def test_entry_param_index_tags_real_surface_params():
    """`main`'s real params are `a`, `b`; the compiler inserts an implicit
    `n` (array size) ahead of them, which should not get tagged."""
    graph = pg.from_futhark(INNER_PROD)

    entry_main_index = next(i for i, f in enumerate(graph.function) if f.name == "entry_main")
    entry_instruction = next(
        i
        for i, n in enumerate(graph.node)
        if n.type == Node.INSTRUCTION and n.function == entry_main_index and n.text == "entry"
    )
    param_edges = sorted(
        (e for e in graph.edge if e.flow == Edge.DATA and e.source == entry_instruction),
        key=lambda e: e.position,
    )
    param_vars = [e.target for e in param_edges]
    assert len(param_vars) == 3
    assert all(graph.node[v].type == Node.VARIABLE for v in param_vars)

    tagged = {
        v: graph.node[v].features.feature["entry_param_index"].int64_list.value[0]
        for v in param_vars
        if "entry_param_index" in graph.node[v].features.feature
    }
    assert sorted(tagged.values()) == [0, 1]

    untagged = [v for v in param_vars if v not in tagged]
    assert len(untagged) == 1

    type_text_by_var = {
        e.target: graph.node[e.source].text
        for e in graph.edge
        if e.flow == Edge.TYPE and e.target in param_vars
    }
    assert type_text_by_var[untagged[0]] == "i64"


def test_import_dir_resolves_imports(tmp_path):
    (tmp_path / "helper.fut").write_text("def double (x: i32): i32 = x * 2\n")
    src = 'import "helper"\n\ndef main (n: i32): i32 = double n\n'

    with pytest.raises(pg.GraphCreationError):
        pg.from_futhark(src)

    graph = pg.from_futhark(src, import_dir=tmp_path)
    assert any(f.name == "entry_main" for f in graph.function)


if __name__ == "__main__":
    main()
