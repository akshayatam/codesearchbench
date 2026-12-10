"""Source-preserving removal of Python docstrings and comments."""

import ast
import copy
import io
import tokenize
from dataclasses import dataclass


@dataclass(frozen=True)
class Transformation:
    code: str
    status: str
    docstrings_removed: int
    comments_removed: int
    error: str | None = None


def _character_offset(
    lines: list[str],
    line_number: int,
    byte_column: int,
) -> int:
    """Convert AST UTF-8 byte columns into string offsets."""
    prefix = "".join(lines[: line_number - 1])
    line = lines[line_number - 1]

    column = len(line.encode("utf-8")[:byte_column].decode("utf-8"))
    return len(prefix) + column


class _ReplaceDocstrings(ast.NodeTransformer):
    """Replace actual docstring statements with no-op statements."""

    count: int

    def __init__(self) -> None:
        self.count = 0
        self.locations: list[tuple[int, int, int, int]] = []

    def _process(self, node: ast.AST) -> ast.AST:
        body = node.body

        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            statement = body[0]

            self.locations.append(
                (
                    statement.lineno,
                    statement.col_offset,
                    statement.end_lineno,
                    statement.end_col_offset,
                )
            )

            body[0] = ast.copy_location(
                ast.Pass(),
                statement,
            )
            self.count += 1

        return self.generic_visit(node)

    def visit_Module(self, node: ast.Module) -> ast.AST:
        return self._process(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._process(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._process(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return self._process(node)


def _strip_comments(source: str) -> tuple[str, int]:
    """Remove COMMENT tokens without touching string literals."""
    lines = source.splitlines(keepends=True)
    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line))

    edits = []

    tokens = tokenize.generate_tokens(io.StringIO(source).readline)

    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue

        start = offsets[token.start[0] - 1] + token.start[1]
        end = offsets[token.end[0] - 1] + token.end[1]
        edits.append((start, end))

    for start, end in reversed(edits):
        source = source[:start] + source[end:]

    return source, len(edits)


def _strip_legacy_function_docstrings(
    source: str,
) -> tuple[str, int]:
    """Remove simple function docstrings when AST parsing fails.

    Only handles a standalone STRING statement immediately
    after a function body's INDENT token.
    """
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))

    lines = source.splitlines(keepends=True)
    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line))

    edits = []

    for index, token in enumerate(tokens):
        if token.type != tokenize.NAME or token.string != "def":
            continue

        # Find the function's indented body.
        body_index = None

        for next_index in range(index + 1, len(tokens)):
            candidate = tokens[next_index]

            if candidate.type == tokenize.INDENT:
                body_index = next_index
                break

            if candidate.type == tokenize.ENDMARKER:
                break

        if body_index is None:
            continue

        first = tokens[body_index + 1]

        if first.type != tokenize.STRING:
            continue

        # Limit this fallback to a standalone string statement.
        following = tokens[body_index + 2]
        if following.type != tokenize.NEWLINE:
            continue

        start = offsets[first.start[0] - 1] + first.start[1]
        end = offsets[first.end[0] - 1] + first.end[1]

        original = source[start:end]
        replacement = "pass" + "\n" * original.count("\n")

        edits.append((start, end, replacement))

    for start, end, replacement in reversed(edits):
        source = source[:start] + replacement + source[end:]

    return source, len(edits)


def transform_code(source: str) -> Transformation:
    """Strip documentation, validating parseable transformations."""
    try:
        original_tree = ast.parse(source)

    except SyntaxError as exc:
        try:
            legacy_code, removed = _strip_legacy_function_docstrings(source)

            cleaned, comments = _strip_comments(legacy_code)

        except (tokenize.TokenError, IndentationError) as token_exc:
            return Transformation(
                code=source,
                status="unparsed",
                docstrings_removed=0,
                comments_removed=0,
                error=f"{exc}; tokenizer: {token_exc}",
            )

        return Transformation(
            code=cleaned,
            status="legacy_tokenized" if removed else "unparsed",
            docstrings_removed=removed,
            comments_removed=comments,
            error=str(exc),
        )

    expected_tree = copy.deepcopy(original_tree)
    transformer = _ReplaceDocstrings()
    transformer.visit(expected_tree)

    lines = source.splitlines(keepends=True)
    edits = []

    for start_line, start_col, end_line, end_col in transformer.locations:
        start = _character_offset(lines, start_line, start_col)
        end = _character_offset(lines, end_line, end_col)

        original_segment = source[start:end]
        replacement = "pass" + "\n" * original_segment.count("\n")
        edits.append((start, end, replacement))

    # Apply edits from the end so earlier offsets remain valid.
    transformed = source

    for start, end, replacement in sorted(edits, reverse=True):
        transformed = transformed[:start] + replacement + transformed[end:]

    transformed, comments = _strip_comments(transformed)

    # Verify that no executable AST nodes changed.
    actual_tree = ast.parse(transformed)

    if ast.dump(expected_tree) != ast.dump(actual_tree):
        raise ValueError("Transformed AST differs from expected AST")

    return Transformation(
        code=transformed,
        status="transformed",
        docstrings_removed=transformer.count,
        comments_removed=comments,
    )
