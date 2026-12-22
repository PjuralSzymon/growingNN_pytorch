"""Tests for the documentation content generator."""

from generate_content import MarkdownRenderer, inline_markup


def test_inline_markup_renders_markdown_image() -> None:
    """A Markdown image should become a lazy-loaded HTML image."""

    # Arrange
    markdown = "![MNIST validation accuracy](/assets/experiments/mnist-val-acc.png)"

    # Act
    rendered = inline_markup(markdown, [])

    # Assert
    assert rendered == (
        '<img src="/assets/experiments/mnist-val-acc.png" '
        'alt="MNIST validation accuracy" loading="lazy">'
    )


def test_inline_markup_highlights_a_value_in_green() -> None:
    """The :g[...]: marker should become a highlighted value."""

    # Arrange
    markdown = "ours: :g[98.4]:, theirs: 98.2"

    # Act
    rendered = inline_markup(markdown, [])

    # Assert
    assert rendered == 'ours: <span class="green-value">98.4</span>, theirs: 98.2'


def test_markdown_renderer_renders_table() -> None:
    """A Markdown table should become semantic responsive HTML."""

    # Arrange
    markdown = "| Scheduler | Accuracy |\n| --- | ---: |\n| Progress Check | `96.53%` |"

    # Act
    rendered, _ = MarkdownRenderer([]).render(markdown)

    # Assert
    assert rendered == "\n".join(
        [
            '<div class="table-wrap"><table><thead><tr>',
            "<th>Scheduler</th>",
            "<th>Accuracy</th>",
            "</tr></thead><tbody>",
            "<tr>",
            "<td>Progress Check</td>",
            "<td><code>96.53%</code></td>",
            "</tr>",
            "</tbody></table></div>",
        ]
    )


def test_markdown_renderer_renders_figure_caption() -> None:
    """A caption callout should become compact figure-caption HTML."""

    # Arrange
    markdown = "> [!CAPTION] Figure 1. Training accuracy by epoch."

    # Act
    rendered, _ = MarkdownRenderer([]).render(markdown)

    # Assert
    assert rendered == '<p class="figure-caption">Figure 1. Training accuracy by epoch.</p>'


def test_markdown_renderer_leaves_out_comments_but_keeps_them_in_code() -> None:
    """A comment line is a note for the authors of a page, unless it is part of a code example."""

    # Arrange
    markdown = "<!-- written by a script -->\nShown text.\n<!-- end -->\n\n```html\n<!-- example -->\n```"

    # Act
    rendered, _ = MarkdownRenderer([]).render(markdown)

    # Assert
    assert "<p>Shown text.</p>" in rendered
    assert "written by a script" not in rendered
    assert "end --" not in rendered
    assert "example" in rendered


def test_markdown_renderer_lets_a_wide_image_scroll_sideways() -> None:
    """An image marked as wide should get a frame that scrolls, instead of being shrunk to the page."""

    # Arrange
    markdown = ":wide[![A network](/assets/network.svg)]:"

    # Act
    rendered, _ = MarkdownRenderer([]).render(markdown)

    # Assert
    assert '<span class="wide-image" tabindex="0"><img src="/assets/network.svg" alt="A network" loading="lazy"></span>' in rendered


def test_markdown_renderer_lets_only_the_marked_table_scroll() -> None:
    """A long table marked as scrolling should get a frame of its own; the table after it should not."""

    # Arrange
    table = "| Seed | Gain |\n| --- | ---: |\n| 1 | +1.7 |"

    # Act
    rendered, _ = MarkdownRenderer([]).render(f":scroll-table:\n{table}\n\nText\n\n{table}")

    # Assert
    assert rendered.count('<div class="table-wrap scroll-table" tabindex="0"><table>') == 1
    assert rendered.count('<div class="table-wrap"><table>') == 1
    assert rendered.index("scroll-table") < rendered.index("<p>Text</p>")
    assert ":scroll-table:" not in rendered
