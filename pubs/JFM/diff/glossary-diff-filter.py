#!/usr/bin/env python3

import difflib
import re
import sys


GLS_RE = re.compile(r"\\gls\s*\{([^{}]+)\}")
GLSPL_RE = re.compile(r"\\glspl\s*\{([^{}]+)\}")

NEWSYM_START_RE = re.compile(r"\\newsym\s*\{")
NEWABBREVIATION_START_RE = re.compile(
    r"\\newabbreviation(?:\s*\[[^\]]*\])?\s*\{"
)
DIFF_BEGIN_RE = re.compile(r"\\DIF(?P<kind>add|del)begin(?P<fl>FL)?")
DIFF_WRAPPER_RE = re.compile(r"\\DIF(?P<kind>add|del)(?P<fl>FL)?(?=\{)")
DIFF_MARKER_RE = re.compile(
    r"\\DIF(?P<kind>add|del)(?P<position>begin|end)(?P<fl>FL)?"
)


# ---------------------------------------------------------------------------
# Balanced-brace parsing
# ---------------------------------------------------------------------------

def read_braced_argument(text, start):
    """
    Read a LaTeX {...} argument starting at `start`.

    Returns:
        (contents, position_after_closing_brace)

    Handles arbitrary nested braces, e.g.

        {\\ddot{\\xi}}

    and:

        {\\gls{acr-pto} force}
    """

    if start >= len(text) or text[start] != "{":
        raise ValueError(f"expected '{{' at position {start}")

    depth = 0
    i = start

    while i < len(text):
        char = text[i]

        if char == "%":
            newline = text.find("\n", i)
            if newline == -1:
                break
            i = newline + 1
            continue

        # Ignore escaped characters.
        if char == "\\":
            i += 2
            continue

        if char == "{":
            depth += 1

        elif char == "}":
            depth -= 1

            if depth == 0:
                return text[start + 1:i], i + 1

        i += 1

    raise ValueError("unmatched '{'")


def skip_whitespace(text, pos):
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos
def strip_diff_wrappers(text):
    """Strip nested \\DIFadd{...} and \\DIFdel{...} wrappers."""
    commands = (r"\DIFadd", r"\DIFdel", r"\DIFaddFL", r"\DIFdelFL")

    output = []
    pos = 0

    while pos < len(text):
        matched = False

        for command in commands:
            if not text.startswith(command, pos):
                continue

            command_end = pos + len(command)

            # Only match a wrapper followed by a braced argument.
            if command_end < len(text) and text[command_end] == "{":
                content, end_pos = read_braced_argument(text, command_end)

                # Recursively strip wrappers within the argument.
                output.append(strip_diff_wrappers(content))
                pos = end_pos
                matched = True
                break

        if not matched:
            output.append(text[pos])
            pos += 1

    return "".join(output)


def comparison_normalize(text, glossary_map):
    """Normalize a diff hunk for equivalence testing."""
    text = re.sub(r"(?m)^%DIFDELCMD < ?", "", text)
    text = text.replace("%%%", "")
    text = strip_diff_wrappers(text)
    text = normalize(text, glossary_map)
    text = text.replace(r"\textrm", r"\mathrm")
    text = text.replace(r"\ ", r"\,")

    # Ignore whitespace for equivalence testing.
    return re.sub(r"\s+", "", text)
# ---------------------------------------------------------------------------
# Extract glossary definitions
# ---------------------------------------------------------------------------

def extract_glossary_map(text):
    """
    Extract:

        \\newsym{D-d}{D_d}{Description}

    as:

        sym-D-d -> D_d

    and:

        \\newabbreviation[type=econ]{acr-lcoe}{LCOE}{Levelized Cost of Energy}

    as:

        acr-lcoe -> LCOE
    """

    mappings = {}

    # -----------------------------------------------------------------------
    # \newsym
    # -----------------------------------------------------------------------

    for match in NEWSYM_START_RE.finditer(text):
        pos = match.end() - 1

        try:
            key, pos = read_braced_argument(text, pos)

            pos = skip_whitespace(text, pos)
            symbol, pos = read_braced_argument(text, pos)

            pos = skip_whitespace(text, pos)
            _, pos = read_braced_argument(text, pos)

        except ValueError as exc:
            print(
                f"WARNING: could not parse \\newsym near position "
                f"{match.start()}: {exc}",
                file=sys.stderr,
            )
            continue

        mappings[f"sym-{key}"] = symbol

    # -----------------------------------------------------------------------
    # \newabbreviation
    # -----------------------------------------------------------------------

    for match in NEWABBREVIATION_START_RE.finditer(text):
        pos = match.end() - 1

        try:
            key, pos = read_braced_argument(text, pos)

            pos = skip_whitespace(text, pos)
            abbreviation, pos = read_braced_argument(text, pos)

            pos = skip_whitespace(text, pos)
            _, pos = read_braced_argument(text, pos)

        except ValueError as exc:
            print(
                f"WARNING: could not parse \\newabbreviation near position "
                f"{match.start()}: {exc}",
                file=sys.stderr,
            )
            continue

        mappings[key] = abbreviation

    return mappings


# ---------------------------------------------------------------------------
# Normalize glossary references
# ---------------------------------------------------------------------------
def normalize(text, glossary_map):
    """
    Replace \\gls{...} and \\glspl{...} with their literal forms.

    Used only for equivalence comparison.
    """

    def replace_glspl(match):
        key = match.group(1)

        if key in glossary_map:
            return glossary_map[key] + "s"

        print(
            f"WARNING: unknown glossary key: {key}",
            file=sys.stderr,
        )

        return match.group(0)

    def replace_gls(match):
        key = match.group(1)

        if key in glossary_map:
            return glossary_map[key]

        print(
            f"WARNING: unknown glossary key: {key}",
            file=sys.stderr,
        )

        return match.group(0)

    text = GLSPL_RE.sub(replace_glspl, text)
    text = GLS_RE.sub(replace_gls, text)

    return text


def tex_tokens(text, glossary_map, group_ids=None, expanding=frozenset()):
    """Tokenize TeX while preserving each token's source span."""
    if group_ids is None:
        group_ids = [0]

    tokens = []
    pos = 0

    def add_token(value, start, end, group=None):
        tokens.append((value, start, end, group))

    while pos < len(text):
        char = text[pos]

        if char == "%":
            newline = text.find("\n", pos)
            pos = len(text) if newline == -1 else newline + 1
            continue

        if char.isspace():
            pos += 1
            continue

        if char == "\\":
            command_match = re.match(r"\\([A-Za-z@]+|.)", text[pos:])
            if command_match is None:
                add_token(char, pos, pos + 1)
                pos += 1
                continue

            command = command_match.group(1)
            command_end = pos + command_match.end()

            if command in ("gls", "glspl"):
                argument_start = skip_whitespace(text, command_end)
                if argument_start < len(text) and text[argument_start] == "{":
                    key, end = read_braced_argument(text, argument_start)
                    if key in glossary_map and key not in expanding:
                        group_ids[0] += 1
                        group = group_ids[0]
                        value = glossary_map[key]
                        if command == "glspl":
                            value += "s"
                        expanded = tex_tokens(
                            value,
                            glossary_map,
                            group_ids,
                            expanding | {key},
                        )
                        if expanded:
                            for token_value, _, _, _ in expanded:
                                add_token(token_value, pos, end, group)
                        else:
                            add_token((command, key), pos, end, group)
                    else:
                        add_token((command, key), pos, end)
                    pos = end
                    continue

            if command == "textrm":
                command = "mathrm"
            elif command == " " or text[pos:command_end] == r"\,":
                command = r"\,"

            argument_start = skip_whitespace(text, command_end)
            if (
                command_match.group(1)[0].isalpha()
                and argument_start < len(text)
                and text[argument_start] == "{"
            ):
                arguments = []
                end = argument_start
                while end < len(text) and text[end] == "{":
                    argument, end = read_braced_argument(text, end)
                    arguments.append(
                        tuple(
                            token[0]
                            for token in tex_tokens(
                                argument,
                                glossary_map,
                                group_ids,
                                expanding,
                            )
                        )
                    )
                    next_argument = skip_whitespace(text, end)
                    if (
                        next_argument >= len(text)
                        or text[next_argument] != "{"
                    ):
                        break
                    end = next_argument
                add_token(
                    ("command-arguments", "\\" + command, tuple(arguments)),
                    pos,
                    end,
                )
                pos = end
                continue

            add_token("\\" + command, pos, command_end)
            pos = command_end
            continue

        if char in "^_":
            atom_start = pos + 1
            while atom_start < len(text) and text[atom_start].isspace():
                atom_start += 1

            if atom_start == len(text):
                add_token(char, pos, pos + 1)
                pos += 1
                continue

            if text[atom_start] == "{":
                _, end = read_braced_argument(text, atom_start)
            elif text[atom_start] == "\\":
                command_match = re.match(r"\\([A-Za-z@]+|.)", text[atom_start:])
                end = atom_start + command_match.end()
                argument_start = skip_whitespace(text, end)
                if argument_start < len(text) and text[argument_start] == "{":
                    _, end = read_braced_argument(text, argument_start)
            else:
                end = atom_start + 1

            atom_text = text[atom_start:end]
            if text[atom_start] == "{":
                atom_text = atom_text[1:-1]

            atom_values = tuple(
                token[0]
                for token in tex_tokens(
                    atom_text,
                    glossary_map,
                    group_ids,
                    expanding,
                )
            )
            add_token(("script", char, atom_values), pos, end)
            pos = end
            continue

        if char == "{":
            add_token(char, pos, pos + 1)
            pos += 1
            continue

        if char == "}":
            add_token(char, pos, pos + 1)
            pos += 1
            continue

        if char.isalnum():
            end = pos + 1
            while end < len(text) and text[end].isalnum():
                end += 1
            add_token(text[pos:end], pos, end)
            pos = end
            continue

        add_token(char, pos, pos + 1)
        pos += 1

    return tokens


def has_balanced_braces(text):
    """Return whether a TeX fragment has balanced, unescaped braces."""
    depth = 0
    pos = 0

    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
        pos += 1

    return depth == 0


def partial_diff_markup(old, new, glossary_map, fl):
    """Keep shared TeX tokens unmarked and wrap only changed spans."""
    if "%" in old or "%" in new or r"\DIF" in old or r"\DIF" in new:
        return None

    old_tokens = tex_tokens(old, glossary_map)
    new_tokens = tex_tokens(new, glossary_map)
    if not old_tokens or not new_tokens:
        return None

    old_values = [token[0] for token in old_tokens]
    new_values = [token[0] for token in new_tokens]
    matcher = difflib.SequenceMatcher(
        a=old_values,
        b=new_values,
        autojunk=False,
    )

    def complete_groups(tokens, start, end):
        groups = {}
        for index, (_, _, _, group) in enumerate(tokens):
            if group is not None:
                groups.setdefault(group, [index, index])[1] = index
        return all(
            group_start >= start and group_end < end
            for group_start, group_end in groups.values()
            if group_start < end and group_end >= start
        )

    blocks = []
    for old_start, new_start, length in matcher.get_matching_blocks():
        if length == 0:
            continue
        if complete_groups(old_tokens, old_start, old_start + length) and complete_groups(
            new_tokens,
            new_start,
            new_start + length,
        ):
            blocks.append((old_start, new_start, length))

    significant_matches = sum(
        1
        for old_start, _, length in blocks
        for value in old_values[old_start:old_start + length]
        if isinstance(value, tuple)
        or any(char.isalnum() or char == "\\" for char in value)
    )
    if significant_matches < 2:
        return None

    opcodes = []
    old_index = new_index = 0
    for old_start, new_start, length in blocks:
        if old_start > old_index or new_start > new_index:
            opcodes.append(
                (False, old_index, old_start, new_index, new_start)
            )
        opcodes.append(
            (
                True,
                old_start,
                old_start + length,
                new_start,
                new_start + length,
            )
        )
        old_index = old_start + length
        new_index = new_start + length

    if old_index < len(old_tokens) or new_index < len(new_tokens):
        opcodes.append(
            (False, old_index, len(old_tokens), new_index, len(new_tokens))
        )

    if not any(not equal for equal, *_ in opcodes):
        return None

    def token_start(tokens, index, text_length):
        return tokens[index][1] if index < len(tokens) else text_length

    def token_end(tokens, index):
        return tokens[index - 1][2] if index else 0

    if fl:
        del_begin, del_cmd, del_end = (
            r"\DIFdelbeginFL ",
            r"\DIFdelFL",
            r"\DIFdelendFL",
        )
        add_begin, add_cmd, add_end = (
            r"\DIFaddbeginFL ",
            r"\DIFaddFL",
            r"\DIFaddendFL",
        )
    else:
        del_begin, del_cmd, del_end = (
            r"\DIFdelbegin ",
            r"\DIFdel",
            r"\DIFdelend",
        )
        add_begin, add_cmd, add_end = (
            r"\DIFaddbegin ",
            r"\DIFadd",
            r"\DIFaddend",
        )

    output = []
    old_cursor = new_cursor = 0
    for equal, old_start, old_end, new_start, new_end in opcodes:
        old_start_pos = token_start(old_tokens, old_start, len(old))
        new_start_pos = token_start(new_tokens, new_start, len(new))
        old_end_pos = (
            token_end(old_tokens, old_end)
            if old_end > old_start
            else old_start_pos
        )
        new_end_pos = (
            token_end(new_tokens, new_end)
            if new_end > new_start
            else new_start_pos
        )

        if equal:
            output.append(new[new_cursor:new_end_pos])
        else:
            deletion_gap = ""
            if old_end > old_start and new_end == new_start:
                gap = new[new_cursor:new_start_pos]
                deletion_gap = " " if "\n" in gap else gap
            output.append(new[new_cursor:new_start_pos])
            old_part = old[old_start_pos:old_end_pos]
            new_part = new[new_start_pos:new_end_pos]
            if (
                "$" in old_part
                or "$" in new_part
                or not has_balanced_braces(old_part)
                or not has_balanced_braces(new_part)
            ):
                return None
            if old_part:
                output.append(
                    f"{del_begin}{del_cmd}{{{old_part}}}{del_end}"
                )
            if new_part:
                output.append(
                    f"{add_begin}{add_cmd}{{{new_part}}}{add_end}"
                )
            output.append(deletion_gap)

        old_cursor = old_end_pos
        new_cursor = new_end_pos

    output.append(new[new_cursor:])
    return "".join(output)


# ---------------------------------------------------------------------------
# Parse one latexdiff deletion/addition pair
# ---------------------------------------------------------------------------
def find_diff_block_end(text, pos, kind, fl):
    """Find a block's end marker while accounting for nested diff blocks."""
    stack = [(kind, fl)]

    for match in DIFF_MARKER_RE.finditer(text, pos):
        marker = (
            match.group("kind"),
            match.group("fl") is not None,
        )
        if match.group("position") == "begin":
            stack.append(marker)
        elif marker == stack[-1]:
            stack.pop()
            if not stack:
                return match.start(), match.end()

    return None


def parse_diff_block(text, pos, kind, fl):
    """
    Parse one latexdiff block.

    Supports both:

        \\DIFaddbegin \\DIFadd{...} \\DIFaddend

    and:

        \\DIFaddbegin ... \\DIFaddend

    The content is parsed with balanced braces, so nested \\gls{...}
    commands are handled correctly.

    Returns:
        (content, end_position)

    or None if the block cannot be parsed.
    """

    if fl:
        begin = rf"\DIF{kind}beginFL"
        command = rf"\DIF{kind}FL"
    else:
        begin = rf"\DIF{kind}begin"
        command = rf"\DIF{kind}"

    if not text.startswith(begin, pos):
        return None

    pos += len(begin)
    pos = skip_whitespace(text, pos)

    # ---------------------------------------------------------------
    # Explicit \DIFadd{...} / \DIFdel{...} wrapper, possibly followed
    # by unwrapped content within the begin/end block.
    # ---------------------------------------------------------------

    if text.startswith(command, pos):
        command_end = pos + len(command)

        if command_end < len(text) and text[command_end] == "{":
            content, pos = read_braced_argument(text, command_end)
            end_marker = find_diff_block_end(text, pos, kind, fl)
            if end_marker is None:
                return None
            end_pos, after_end = end_marker
            return content + text[pos:end_pos], after_end

    end_marker = find_diff_block_end(text, pos, kind, fl)
    if end_marker is None:
        return None

    end_pos, after_end = end_marker
    return text[pos:end_pos], after_end


def parse_diff_pair(text, start):
    """
    Parse a complete adjacent latexdiff deletion/addition pair.

    Both braced and unbraced DIF blocks are supported.
    """

    pos = start

    # ---------------------------------------------------------------
    # Determine FL vs non-FL
    # ---------------------------------------------------------------

    if text.startswith(r"\DIFdelbeginFL", pos):
        fl = True
    elif text.startswith(r"\DIFdelbegin", pos):
        fl = False
    else:
        return None

    # ---------------------------------------------------------------
    # Parse deletion
    # ---------------------------------------------------------------

    result = parse_diff_block(text, pos, "del", fl)

    if result is None:
        return None

    old, pos = result

    pos = skip_whitespace(text, pos)

    # ---------------------------------------------------------------
    # Parse addition
    # ---------------------------------------------------------------

    result = parse_diff_block(text, pos, "add", fl)

    if result is None:
        return None

    new, pos = result

    return old, new, pos


def diff_pair_content_spans(text, start):
    """Return the raw content spans for a complete deletion/addition pair."""
    if text.startswith(r"\DIFdelbeginFL", start):
        fl = True
    elif text.startswith(r"\DIFdelbegin", start):
        fl = False
    else:
        return None

    del_begin = r"\DIFdelbeginFL" if fl else r"\DIFdelbegin"
    add_begin = r"\DIFaddbeginFL" if fl else r"\DIFaddbegin"
    del_content_start = start + len(del_begin)
    del_end_marker = find_diff_block_end(
        text,
        del_content_start,
        "del",
        fl,
    )
    if del_end_marker is None:
        return None
    del_end_start, del_end_after = del_end_marker

    add_start = skip_whitespace(text, del_end_after)
    if not text.startswith(add_begin, add_start):
        return None
    add_content_start = add_start + len(add_begin)
    add_end_marker = find_diff_block_end(
        text,
        add_content_start,
        "add",
        fl,
    )
    if add_end_marker is None:
        return None
    add_end_start, add_end_after = add_end_marker

    return (
        del_content_start,
        del_end_start,
        add_content_start,
        add_end_start,
        add_end_after,
    )


def strip_diff_side(text, keep_kind):
    """Keep one side of nested latexdiff markup and discard the other."""
    output = []
    pos = 0

    while pos < len(text):
        begin_match = DIFF_BEGIN_RE.search(text, pos)
        wrapper_match = DIFF_WRAPPER_RE.search(text, pos)
        matches = [
            match
            for match in (begin_match, wrapper_match)
            if match is not None
        ]

        if not matches:
            output.append(text[pos:])
            break

        match = min(matches, key=lambda candidate: candidate.start())
        start = match.start()
        output.append(text[pos:start])
        kind = match.group("kind")

        try:
            if match.re is DIFF_BEGIN_RE:
                parsed = parse_diff_block(
                    text,
                    start,
                    kind,
                    match.group("fl") is not None,
                )
                if parsed is None:
                    output.append(text[start:match.end()])
                    pos = match.end()
                    continue
                content, end_pos = parsed
            else:
                content, end_pos = read_braced_argument(text, match.end())
        except ValueError as exc:
            print(
                f"WARNING: could not parse nested diff near position "
                f"{start}: {exc}",
                file=sys.stderr,
            )
            output.append(text[start:match.end()])
            pos = match.end()
            continue

        if kind == keep_kind:
            output.append(strip_diff_side(content, keep_kind))
        pos = end_pos

    return "".join(output)


def comparison_tokens(text, glossary_map):
    """Return TeX tokens used to compare diff sides semantically."""
    text = re.sub(r"(?m)^%DIFDELCMD < ?", "", text)
    text = text.replace("%%%", "")
    values = []
    for token in tex_tokens(text, glossary_map):
        value = token[0]
        if isinstance(value, str):
            match = re.fullmatch(
                r"(\d+)([A-Za-z]+)|([A-Za-z]+)(\d+)",
                value,
            )
            if match is not None:
                values.extend(part for part in match.groups() if part)
                continue
        values.append(value)
    return tuple(values)


# ---------------------------------------------------------------------------
# Remove equivalent diffs
# ---------------------------------------------------------------------------

def remove_equivalent_diffs(text, glossary_map):
    """
    Find adjacent latexdiff deletion/addition pairs.

    If their contents become identical after replacing \\gls{...} with
    the corresponding literal symbol/abbreviation, remove the diff markup
    and keep the new content.
    """

    output = []
    pos = 0

    while pos < len(text):

        # Look for the next possible deletion block.
        match = re.search(r"\\DIFdelbegin(?:FL)?", text[pos:])

        if match is None:
            output.append(text[pos:])
            break

        start = pos + match.start()

        # Copy everything before the candidate diff unchanged.
        output.append(text[pos:start])

        try:
            parsed = parse_diff_pair(text, start)
        except ValueError as exc:
            print(
                f"WARNING: could not parse diff near position "
                f"{start}: {exc}",
                file=sys.stderr,
            )
            output.append(text[start])
            pos = start + 1
            continue

        if parsed is None:
            # This wasn't a complete deletion/addition pair.
            output.append(text[start])
            pos = start + 1
            continue

        old, new, end_pos = parsed

        old_side = strip_diff_side(old, "del")
        new_side = strip_diff_side(new, "add")
        if (
            new_side
            and new_side[-1].isspace()
            and end_pos < len(text)
            and text[end_pos].isspace()
        ):
            new_side = new_side.rstrip()

        equivalent = comparison_tokens(
            old_side,
            glossary_map,
        ) == comparison_tokens(
            new_side,
            glossary_map,
        )
        if equivalent:
            replacement = new_side
        else:
            partial = partial_diff_markup(
                old_side,
                new_side,
                glossary_map,
                text.startswith(r"\DIFdelbeginFL", start),
            )
            replacement = partial

        if replacement is None:
            spans = diff_pair_content_spans(text, start)
            if spans is None:
                output.append(text[start:end_pos])
            else:
                (
                    del_content_start,
                    del_end_start,
                    add_content_start,
                    add_end_start,
                    add_end_after,
                ) = spans
                old_content = text[del_content_start:del_end_start]
                new_content = text[add_content_start:add_end_start]
                has_nested_diffs = (
                    DIFF_BEGIN_RE.search(old_content) is not None
                    or DIFF_BEGIN_RE.search(new_content) is not None
                )
                if not has_nested_diffs:
                    output.append(text[start:end_pos])
                else:
                    output.append(text[start:del_content_start])
                    output.append(
                        remove_equivalent_diffs(old_content, glossary_map)
                    )
                    output.append(text[del_end_start:add_content_start])
                    output.append(
                        remove_equivalent_diffs(new_content, glossary_map)
                    )
                    output.append(text[add_end_start:add_end_after])
            pos = end_pos
            continue

        punctuation = re.match(
            r"(?P<leading>\s*)(?P<closers>[\)\]\}]+)?"
            r"(?P<between>\s*)(?P<punct>[.,;:!?])",
            text[end_pos:],
        )
        if punctuation is not None and (
            punctuation.group("leading")
            or punctuation.group("between")
            or (new_side and new_side[-1].isspace())
        ):
            output.append(replacement.rstrip())
            output.append(
                (punctuation.group("closers") or "")
                + punctuation.group("punct")
            )
            pos = end_pos + punctuation.end()
        else:
            output.append(replacement)
            pos = end_pos

    return "".join(output)


def ensure_difauxcmd_line_ends(text):
    """Keep content after inline %DIFAUXCMD markers outside the comment."""
    return re.sub(r"%DIFAUXCMD(?=[^\r\n])", "%DIFAUXCMD\n", text)


def ensure_diff_word_spacing(text):
    """Preserve a space after diff markup before following prose words."""
    text = re.sub(
        r"(\\DIF(?:add|del)endFL|\\DIF(?:add|del)end(?!FL))(?=[A-Za-z])",
        r"\1{}",
        text,
    )

    addends_with_trailing_space = set()
    for match in re.finditer(r"\\DIFadd(?:FL)?(?=\{)", text):
        try:
            content, end = read_braced_argument(text, match.end())
        except ValueError:
            continue
        if content and content[-1].isspace():
            end_marker = re.match(r"\\DIFaddend(?:FL)?", text[end:])
            if end_marker is not None:
                addends_with_trailing_space.add(end + end_marker.end())

    def preserve_word_boundary(match):
        if match.end(1) in addends_with_trailing_space:
            return match.group(0)
        return match.group(1) + r"\ "

    return re.sub(
        r"(\\DIFaddend(?:FL)?)[ \t]+(?=[A-Za-z])",
        preserve_word_boundary,
        text,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    text = sys.stdin.read()

    glossary_map = extract_glossary_map(text)

    text = remove_equivalent_diffs(text, glossary_map)
    text = ensure_diff_word_spacing(text)
    text = ensure_difauxcmd_line_ends(text)

    sys.stdout.write(text)

if __name__ == "__main__":
    main()