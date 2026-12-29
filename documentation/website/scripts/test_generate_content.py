"""Tests for the documentation content generator."""

import json

from generate_content import EXPERIMENT_GROUPS, MarkdownRenderer, inline_markup, load_pages, page_category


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


def test_inline_markup_writes_text_in_red() -> None:
    """The :r[...]: marker should become red text, also around bold text."""

    # Arrange
    markdown = ":r[**log loss** was not tested]:"

    # Act
    rendered = inline_markup(markdown, [])

    # Assert
    assert rendered == '<span class="red-text"><strong>log loss</strong> was not tested</span>'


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


def test_every_report_belongs_to_one_group() -> None:
    """groups.json should list the number of every published report once, and nothing else."""

    # Arrange
    reports = [page for page in load_pages() if page.section == "Experiments"]
    groups = json.loads(EXPERIMENT_GROUPS.read_text(encoding="utf-8"))

    # Act
    listed = [number for numbers in groups.values() for number in numbers]

    # Assert
    assert sorted(listed) == [page.source.stem.split("-")[1] for page in reports]
    assert {page_category(page) for page in reports} == set(groups)
