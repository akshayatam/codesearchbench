"""Tests for code-only corpus transformations."""

import ast

from codesearchbench.data.code_only import transform_code


def test_removes_function_docstring():
    source = '''
def get_connection(credentials):
    """Establish a database connection."""
    return connect(credentials)
'''
    result = transform_code(source)

    assert result.status == "transformed"
    assert result.docstrings_removed == 1
    assert "Establish a database connection" not in result.code
    assert "return connect(credentials)" in result.code
    assert ast.get_docstring(ast.parse(result.code).body[0]) is None


def test_preserves_executable_string():
    source = """
def get_status():
    return "Connection established"
"""
    result = transform_code(source)

    assert '"Connection established"' in result.code
    assert result.docstrings_removed == 0


def test_removes_comments():
    source = """
def add(a, b):
    # Explain the addition.
    return a + b  # Inline comment
"""
    result = transform_code(source)

    assert "Explain the addition" not in result.code
    assert "Inline comment" not in result.code
    assert result.comments_removed == 2


def test_preserves_hash_inside_string():
    source = """
def color():
    return "#181818"
"""
    result = transform_code(source)

    assert '"#181818"' in result.code
    assert result.comments_removed == 0


def test_docstring_only_function_remains_valid():
    source = '''
def placeholder():
    """Not implemented yet."""
'''
    result = transform_code(source)

    assert result.status == "transformed"
    assert "Not implemented yet" not in result.code
    assert ast.parse(result.code)


def test_module_class_and_method_docstrings():
    source = '''
"""Module documentation."""

class Store:
    """Class documentation."""

    def save(self):
        """Save a record."""
        return True
'''
    result = transform_code(source)

    assert result.docstrings_removed == 3
    assert result.status == "transformed"
    assert "documentation" not in result.code


def test_unparseable_source_is_reported():
    source = "def incomplete("

    result = transform_code(source)

    assert result.status == "unparsed"
    assert result.error is not None


def test_multiline_docstring():
    source = '''
def example():
    """
    This is a multiline
    documentation string.
    """
    return 42
'''
    result = transform_code(source)

    assert result.status == "transformed"
    assert result.docstrings_removed == 1
    assert "documentation string" not in result.code
    assert "return 42" in result.code


def test_unicode_source():
    source = '''
def café():
    """Returns café information."""
    return "café"
'''
    result = transform_code(source)

    assert result.status == "transformed"
    assert 'return "café"' in result.code
    assert "Returns café information" not in result.code


def test_python2_raise_syntax_with_docstring():
    source = '''
def get_GET_array(request, var_name, fail_silently=True):
    """
    Returns the GET array's contents for the specified variable.
    """

    vals = request.GET.getlist(var_name)
    if not vals:
        if fail_silently:
            return []
        else:
            raise Exception, _("No array called '%(varname)s' in GET variables") % {'varname': var_name}

    return vals
'''

    result = transform_code(source)

    assert result.status == "legacy_tokenized"
    assert result.docstrings_removed == 1
    assert "Returns the GET array's contents" not in result.code
    assert "raise Exception," in result.code
    assert "request.GET.getlist(var_name)" in result.code
