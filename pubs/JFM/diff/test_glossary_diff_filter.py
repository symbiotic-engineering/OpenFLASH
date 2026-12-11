import importlib.util
import unittest
from pathlib import Path


FILTER_PATH = Path(__file__).parent / "glossary-diff-filter.py"
SPEC = importlib.util.spec_from_file_location("glossary_diff_filter", FILTER_PATH)
filter_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(filter_module)


class PartialDiffTests(unittest.TestCase):
    def setUp(self):
        self.glossary_map = {
            "acr-meem": "MEEM",
            "sym-c-p": "c_p",
            "sym-mathbf-A-m": r"\mathbf{A}_m",
            "sym-mathbf-A": r"\mathbf{A}",
            "sym-mathbf-B": r"\mathbf{B}",
            "sym-mathbf-C": r"\mathbf{C}",
            "sym-mathbf-C-0": r"\mathbf{C}_0",
            "sym-h": "h",
            "sym-lambda-0-e": r"\lambda_0^e",
            "sym-vec-b-m": r"\vec{b}_m",
            "sym-vec-b": r"\vec{b}",
            "sym-vec-b-1": r"\vec{b}_1",
            "sym-vec-b-2": r"\vec{b}_2",
            "sym-vec-b-M": r"\vec{b}_M",
        }

    def test_removes_nested_addition_for_equivalent_caption_symbol(self):
        diff = (
            r"\DIFdelbeginFL \DIFdelFL{MEEM $\mathbf{A}_m$ }"
            r"\DIFdelendFL \DIFaddbeginFL \gls{acr-meem} "
            r"\DIFaddFL{$\gls{sym-mathbf-A-m}$ }\DIFaddendFL"
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"\gls{acr-meem} $\gls{sym-mathbf-A-m}$ ",
        )

    def test_removes_braced_script_equivalent_in_cp_equation(self):
        diff = (
            r"\DIFdelbegin \DIFdel{c_{p} }\DIFdelend "
            r"\DIFaddbegin \gls{sym-c-p} \DIFaddend ="
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"\gls{sym-c-p} =",
        )

    def test_unmarks_equivalent_matrix_terms_with_nested_markup(self):
        diff = (
            r"\DIFdelbegin \DIFdel{\mathbf{C}_0 + \mathbf{C} "
            r"\ \mathbf{A}^{-1} \ \mathbf{B}}\DIFdelend "
            r"\DIFaddbegin \DIFadd{\gls{sym-mathbf-C-0} + "
            r"\gls{sym-mathbf-C} \DIFadd{\, }"
            r"\gls{sym-mathbf-A}^{-1} \DIFadd{\, }"
            r"\gls{sym-mathbf-B}}\DIFaddend"
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"\gls{sym-mathbf-C-0} + \gls{sym-mathbf-C} \, "
            r"\gls{sym-mathbf-A}^{-1} \, \gls{sym-mathbf-B}",
        )

    def test_removes_nested_false_square_root_addition(self):
        diff = (
            r"\DIFdelbegin \DIFdel{\lambda_0^e "
            r"\sqrt{2 \lambda_0^e h}}\DIFdelend "
            r"\DIFaddbegin \gls{sym-lambda-0-e}"
            r"\DIFadd{\sqrt{2 \gls{sym-lambda-0-e} "
            r"\gls{sym-h}}}\DIFaddend"
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"\gls{sym-lambda-0-e}\sqrt{2 \gls{sym-lambda-0-e} "
            r"\gls{sym-h}}",
        )

    def test_processes_nested_diffs_when_outer_pair_cannot_be_partial_matched(self):
        diff = (
            r"\DIFdelbeginFL \DIFdelFL{old $x$}\DIFdelendFL "
            r"\DIFaddbeginFL \DIFaddFL{new $y$ and "
            r"\DIFdelbeginFL \DIFdelFL{same}\DIFdelendFL "
            r"\DIFaddbeginFL \DIFaddFL{same}\DIFaddendFL}"
            r"\DIFaddendFL"
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"\DIFdelbeginFL \DIFdelFL{old $x$}\DIFdelendFL "
            r"\DIFaddbeginFL \DIFaddFL{new $y$ and same}\DIFaddendFL",
        )

    def test_removes_math_number_times_symbol_diff(self):
        diff = (
            r"\DIFdelbegin \DIFdel{2h}\DIFdelend "
            r"\DIFaddbegin \DIFadd{2}\gls{sym-h}\DIFaddend"
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"2\gls{sym-h}",
        )

    def test_marks_only_changed_transpose_notation(self):
        old = (
            r"$\vec{b}_m$ such that "
            r"$\vec{b}=[\vec{b}_1,\vec{b}_2,\dots,\vec{b}_M]^T$"
        )
        new = (
            r"$\gls{sym-vec-b-m}$ such that "
            r"$\gls{sym-vec-b}=[\gls{sym-vec-b-1},"
            r"\gls{sym-vec-b-2},\dots,\gls{sym-vec-b-M}]^{\top}$"
        )

        result = filter_module.partial_diff_markup(
            old,
            new,
            self.glossary_map,
            False,
        )

        self.assertIsNotNone(result)
        self.assertIn(r"\DIFdel{^T}", result)
        self.assertIn(r"\DIFadd{^{\top}}", result)
        self.assertNotIn(r"\DIFdel{$\vec{b}_m$", result)

    def test_keeps_command_arguments_together(self):
        old = r"x+\frac{a}{b}+z"
        new = r"x+\frac{a}{c}+z"

        result = filter_module.partial_diff_markup(
            old,
            new,
            self.glossary_map,
            False,
        )

        self.assertEqual(
            result,
            r"x+\DIFdelbegin \DIFdel{\frac{a}{b}}\DIFdelend"
            r"\DIFaddbegin \DIFadd{\frac{a}{c}}\DIFaddend+z",
        )

    def test_does_not_partial_match_reference_labels(self):
        old = r"\ref{eq:internal region}"
        new = r"\ref{eq:interior region}"

        self.assertIsNone(
            filter_module.partial_diff_markup(
                old,
                new,
                self.glossary_map,
                False,
            )
        )

    def test_insertions_and_deletions_do_not_mark_adjacent_words(self):
        inserted = filter_module.partial_diff_markup(
            "alpha beta",
            "alpha added beta",
            self.glossary_map,
            False,
        )
        deleted = filter_module.partial_diff_markup(
            "alpha removed beta",
            "alpha beta",
            self.glossary_map,
            False,
        )

        self.assertEqual(
            inserted,
            r"alpha \DIFaddbegin \DIFadd{added}\DIFaddend beta",
        )
        self.assertEqual(
            deleted,
            r"alpha \DIFdelbegin \DIFdel{removed}\DIFdelend beta",
        )

    def test_deletion_does_not_duplicate_blank_line_whitespace(self):
        new = "alpha\n\nbeta"
        result = filter_module.partial_diff_markup(
            "alpha removed beta",
            new,
            self.glossary_map,
            False,
        )

        self.assertEqual(
            result,
            r"alpha" "\n\n"
            r"\DIFdelbegin \DIFdel{removed}\DIFdelend beta",
        )
        self.assertEqual(result.count("\n"), new.count("\n"))

    def test_partial_diff_preserves_spacing_around_punctuation(self):
        result = filter_module.partial_diff_markup(
            "the old value .",
            "the new value.",
            self.glossary_map,
            False,
        )

        self.assertEqual(
            result,
            r"the \DIFdelbegin \DIFdel{old}\DIFdelend"
            r"\DIFaddbegin \DIFadd{new}\DIFaddend value.",
        )

    def test_filter_removes_space_before_punctuation_at_diff_boundary(self):
        diff = (
            r"\DIFdelbegin \DIFdel{alpha old value}\DIFdelend "
            r"\DIFaddbegin \DIFadd{alpha new value}\DIFaddend ."
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"alpha \DIFdelbegin \DIFdel{old}\DIFdelend"
            r"\DIFaddbegin \DIFadd{new}\DIFaddend value.",
        )

    def test_filter_preserves_word_spacing_from_added_side(self):
        diff = (
            r"\DIFdelbegin \DIFdel{alpha old value }\DIFdelend "
            r"\DIFaddbegin \DIFadd{alpha new value }\DIFaddend word"
        )

        self.assertEqual(
            filter_module.remove_equivalent_diffs(diff, self.glossary_map),
            r"alpha \DIFdelbegin \DIFdel{old}\DIFdelend"
            r"\DIFaddbegin \DIFadd{new}\DIFaddend value word",
        )

    def test_spacing_after_changed_word_before_following_prose(self):
        diff = (
            r"\DIFdelbegin \DIFdel{internal}\DIFdelend"
            r"\DIFaddbegin \DIFadd{interior}\DIFaddend region"
        )
        result = filter_module.remove_equivalent_diffs(
            diff,
            self.glossary_map,
        )

        self.assertEqual(
            filter_module.ensure_diff_word_spacing(result),
            r"\DIFdelbegin \DIFdel{internal}\DIFdelend"
            r"\DIFaddbegin \DIFadd{interior}\DIFaddend\ region",
        )

    def test_separates_diff_end_commands_from_following_words(self):
        diff = (
            r"\DIFdelendonly "
            r"\DIFaddendaxisymmetric "
            r"\DIFdelendFLword "
            r"\DIFaddendFL}"
        )

        self.assertEqual(
            filter_module.ensure_diff_word_spacing(diff),
            r"\DIFdelend{}only "
            r"\DIFaddend{}axisymmetric "
            r"\DIFdelendFL{}word "
            r"\DIFaddendFL}",
        )

    def test_does_not_add_spacing_when_both_diff_sides_end_in_space(self):
        diff = (
            r"\DIFdelbegin \DIFdel{internal }\DIFdelend"
            r"\DIFaddbegin \DIFadd{interior }\DIFaddend region"
        )

        self.assertEqual(
            filter_module.ensure_diff_word_spacing(diff),
            diff,
        )

    def test_newline_after_inline_difauxcmd_marker(self):
        text = r"\mbox{%DIFAUXCMD & continued}"

        self.assertEqual(
            filter_module.ensure_difauxcmd_line_ends(text),
            r"\mbox{%DIFAUXCMD" + "\n" + " & continued}",
        )

    def test_preserves_line_ending_after_difauxcmd_marker(self):
        text = "%DIFAUXCMD\nnext line\n%DIFAUXCMD"

        self.assertEqual(
            filter_module.ensure_difauxcmd_line_ends(text),
            text,
        )


if __name__ == "__main__":
    unittest.main()
