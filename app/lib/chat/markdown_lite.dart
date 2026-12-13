/// A small Markdown subset for chat answers, as plain data (no widgets), so it can be tested on its own.
///
/// Blocks, one per line: paragraph, bullet (`* `, `- ` or `+ `), numbered (`1. ` or `1) `) and heading (`# ` to
/// `### `). A blank line becomes a gap before the next block. Inside a line: `**bold**`, `__bold__`, `*italic*`,
/// `_italic_`, `` `code` `` and `[n]` source markers. A marker only counts when it wraps non-space text on the
/// same line, so `5 * 3`, a lone `*` and snake_case stay as written, and text that is still being written
/// (an unclosed `**` or `*` at the end) shows literally until it closes. Nothing here throws on any input.
library;

enum MdKind { paragraph, bullet, numbered, heading }

/// A run of text with one style. A source marker such as `[2]` has [citation] set (and `[2]` as its text).
class MdSpan {
  const MdSpan(this.text, {this.bold = false, this.italic = false, this.code = false, this.citation});

  final String text;
  final bool bold, italic, code;
  final int? citation;

  @override
  bool operator ==(Object other) =>
      other is MdSpan &&
      other.text == text &&
      other.bold == bold &&
      other.italic == italic &&
      other.code == code &&
      other.citation == citation;

  @override
  int get hashCode => Object.hash(text, bold, italic, code, citation);

  @override
  String toString() =>
      'MdSpan(${[
        if (bold) 'b',
        if (italic) 'i',
        if (code) 'c',
        if (citation != null) '#$citation',
      ].join()}"$text")';
}

class MdBlock {
  const MdBlock(
    this.kind,
    this.spans, {
    this.gapBefore = false,
    this.level = 0,
    this.marker = '',
    this.indent = 0,
  });

  final MdKind kind;
  final List<MdSpan> spans;

  /// A blank line came before this block.
  final bool gapBefore;

  /// Heading level, 1 to 3.
  final int level;

  /// "1." for numbered rows.
  final String marker;

  /// Nesting of list rows, 0 to 3 (every two leading spaces).
  final int indent;

  /// The text of the block without its markers.
  String get plain => spans.map((s) => s.text).join();

  @override
  String toString() => 'MdBlock($kind, $spans, gap: $gapBefore)';
}

final _bullet = RegExp(r'^(\s*)[*+\-]\s+(\S.*)$');
final _numbered = RegExp(r'^(\s*)(\d{1,3})[.)]\s+(\S.*)$');
final _heading = RegExp(r'^\s{0,3}(#{1,3})\s+(\S.*)$');

List<MdBlock> parseMarkdownLite(String text) {
  final blocks = <MdBlock>[];
  var gap = false;
  for (final raw in text.replaceAll('\r\n', '\n').split('\n')) {
    final line = raw.trimRight();
    if (line.trim().isEmpty) {
      gap = blocks.isNotEmpty;
      continue;
    }
    MdBlock block;
    Match? m;
    if ((m = _heading.firstMatch(line)) != null) {
      block = MdBlock(MdKind.heading, parseInlineMarkdown(m!.group(2)!), gapBefore: gap, level: m.group(1)!.length);
    } else if ((m = _bullet.firstMatch(line)) != null) {
      block = MdBlock(
        MdKind.bullet,
        parseInlineMarkdown(m!.group(2)!),
        gapBefore: gap,
        indent: _indent(m.group(1)!),
      );
    } else if ((m = _numbered.firstMatch(line)) != null) {
      block = MdBlock(
        MdKind.numbered,
        parseInlineMarkdown(m!.group(3)!),
        gapBefore: gap,
        marker: '${m.group(2)}.',
        indent: _indent(m.group(1)!),
      );
    } else {
      block = MdBlock(MdKind.paragraph, parseInlineMarkdown(line.trimLeft()), gapBefore: gap);
    }
    blocks.add(block);
    gap = false;
  }
  return blocks;
}

int _indent(String spaces) => (spaces.replaceAll('\t', '    ').length ~/ 2).clamp(0, 3);

bool _space(String ch) => ch.trim().isEmpty;
bool _word(String ch) => RegExp(r'[A-Za-z0-9]').hasMatch(ch);

/// The styled spans of one line.
List<MdSpan> parseInlineMarkdown(String line) => _inline(line, false, false);

List<MdSpan> _inline(String s, bool bold, bool italic) {
  final spans = <MdSpan>[];
  final buffer = StringBuffer();
  void flush() {
    if (buffer.isEmpty) return;
    spans.add(MdSpan(buffer.toString(), bold: bold, italic: italic));
    buffer.clear();
  }

  var i = 0;
  while (i < s.length) {
    final ch = s[i];
    if (ch == '`') {
      final end = s.indexOf('`', i + 1);
      if (end > i + 1) {
        flush();
        spans.add(MdSpan(s.substring(i + 1, end), bold: bold, italic: italic, code: true));
        i = end + 1;
        continue;
      }
    } else if (ch == '[') {
      final m = RegExp(r'^\[(\d{1,2})\]').firstMatch(s.substring(i));
      if (m != null) {
        flush();
        spans.add(MdSpan(m.group(0)!, bold: bold, italic: italic, citation: int.parse(m.group(1)!)));
        i += m.end;
        continue;
      }
    } else if (ch == '*' || ch == '_') {
      final double = i + 1 < s.length && s[i + 1] == ch;
      final marker = double ? ch + ch : ch;
      final open = i + marker.length;
      final closeAt = _closer(s, i, marker);
      if (closeAt != null && open < s.length) {
        flush();
        final inner = s.substring(open, closeAt);
        spans.addAll(_inline(inner, bold || double, italic || !double));
        i = closeAt + marker.length;
        continue;
      }
      // not a marker: the characters stay as written
      buffer.write(marker);
      i += marker.length;
      continue;
    }
    buffer.write(ch);
    i++;
  }
  flush();
  return spans;
}

/// Where the marker opened at [start] closes, or null when it does not count as emphasis.
int? _closer(String s, int start, String marker) {
  final open = start + marker.length;
  final underscore = marker[0] == '_';
  if (open >= s.length || _space(s[open])) return null; // must wrap non-space text
  if (s[open] == marker[0] && marker.length == 1) return null;
  if (underscore && start > 0 && _word(s[start - 1])) return null; // snake_case
  var from = open + 1;
  while (true) {
    final j = s.indexOf(marker, from);
    if (j < 0) return null;
    final before = s[j - 1];
    final after = j + marker.length < s.length ? s[j + marker.length] : '';
    final single = marker.length == 1;
    final good =
        !_space(before) &&
        j > open &&
        !(single && (before == marker || after == marker)) &&
        !(underscore && after.isNotEmpty && _word(after));
    if (good) return j;
    from = j + 1;
  }
}
