import 'package:flutter_test/flutter_test.dart';
import 'package:serpentguard/chat/markdown_lite.dart';

void main() {
  List<MdSpan> inline(String s) => parseInlineMarkdown(s);

  group('blocks', () {
    test('bullets with any of * - +, and indent', () {
      final blocks = parseMarkdownLite('* one\n- two\n+ three\n   * nested');
      expect([for (final b in blocks) b.kind], List.filled(4, MdKind.bullet));
      expect([for (final b in blocks) b.plain], ['one', 'two', 'three', 'nested']);
      expect([for (final b in blocks) b.indent], [0, 0, 0, 1]);
    });

    test('numbered rows with . or )', () {
      final blocks = parseMarkdownLite('1. Stay calm\n2) Call 108');
      expect([for (final b in blocks) b.kind], [MdKind.numbered, MdKind.numbered]);
      expect([for (final b in blocks) b.marker], ['1.', '2.']);
      expect([for (final b in blocks) b.plain], ['Stay calm', 'Call 108']);
    });

    test('headings and blank lines', () {
      final blocks = parseMarkdownLite('# Big\n\n### Small\ntext\n\n\nmore');
      expect(blocks[0].kind, MdKind.heading);
      expect(blocks[0].level, 1);
      expect(blocks[1].level, 3);
      expect(blocks[1].gapBefore, isTrue);
      expect(blocks[2].gapBefore, isFalse);
      expect(blocks[3].gapBefore, isTrue); // many blank lines are one gap
      expect(parseMarkdownLite('\n\nfirst').single.gapBefore, isFalse);
    });

    test('lines that only look like markers stay paragraphs', () {
      for (final line in ['**bold** start', '*italic* start', '-5 degrees', '1.5 litres', '#hashtag', '* ']) {
        expect(parseMarkdownLite(line).single.kind, MdKind.paragraph, reason: line);
      }
    });

    test('empty text has no blocks', () {
      expect(parseMarkdownLite(''), isEmpty);
      expect(parseMarkdownLite('  \n \n'), isEmpty);
    });
  });

  group('inline', () {
    test('bold and italic', () {
      expect(inline('a **b** c'), [const MdSpan('a '), const MdSpan('b', bold: true), const MdSpan(' c')]);
      expect(inline('a __b__ c'), [const MdSpan('a '), const MdSpan('b', bold: true), const MdSpan(' c')]);
      expect(inline('a *b* c'), [const MdSpan('a '), const MdSpan('b', italic: true), const MdSpan(' c')]);
      expect(inline('a _b_ c'), [const MdSpan('a '), const MdSpan('b', italic: true), const MdSpan(' c')]);
      expect(inline('**a *b* c**'), [
        const MdSpan('a ', bold: true),
        const MdSpan('b', bold: true, italic: true),
        const MdSpan(' c', bold: true),
      ]);
    });

    test('triple markers, nested emphasis and code spans inside emphasis', () {
      expect(inline('***x***'), [const MdSpan('x', bold: true, italic: true)]);
      expect(inline('___x___'), [const MdSpan('x', bold: true, italic: true)]);
      expect(inline('**Bold *italic***'), [
        const MdSpan('Bold ', bold: true),
        const MdSpan('italic', bold: true, italic: true),
      ]);
      expect(inline('*use `a*b` here*'), [
        const MdSpan('use ', italic: true),
        const MdSpan('a*b', italic: true, code: true),
        const MdSpan(' here', italic: true),
      ]);
      // unclosed triples fall back to what they are
      expect(inline('***x'), [const MdSpan('***x')]);
      expect(inline('**a*'), [const MdSpan('*'), const MdSpan('a', italic: true)]);
    });

    test('inline code is literal', () {
      expect(inline('use `a*b*c` now'), [const MdSpan('use '), const MdSpan('a*b*c', code: true), const MdSpan(' now')]);
    });

    test('a lone star, math and snake_case stay literal', () {
      expect(inline('5 * 3 = 15'), [const MdSpan('5 * 3 = 15')]);
      expect(inline('a * b * c'), [const MdSpan('a * b * c')]);
      expect(inline('*'), [const MdSpan('*')]);
      expect(inline('use snake_case_names here'), [const MdSpan('use snake_case_names here')]);
      expect(inline('2 ** 3'), [const MdSpan('2 ** 3')]);
    });

    test('unclosed markers show as written', () {
      expect(inline('a **bold'), [const MdSpan('a **bold')]);
      expect(inline('a *it'), [const MdSpan('a *it')]);
      expect(inline('(*Daboia'), [const MdSpan('(*Daboia')]);
      expect(inline('x **'), [const MdSpan('x **')]);
      expect(inline('`open'), [const MdSpan('`open')]);
      expect(inline('see [2'), [const MdSpan('see [2')]);
    });

    test('every prefix of a styled text parses without error', () {
      const text = '* Russell\'s **Viper** (*Daboia russelii*) `x` [4] [2]\n1. a_b_ c\n# **H** _i_';
      for (var i = 0; i <= text.length; i++) {
        expect(() => parseMarkdownLite(text.substring(0, i)), returnsNormally, reason: text.substring(0, i));
      }
    });

    test('citations inside bullets, bold and italic', () {
      expect(inline('see [2][5].'), [
        const MdSpan('see '),
        const MdSpan('[2]', citation: 2),
        const MdSpan('[5]', citation: 5),
        const MdSpan('.'),
      ]);
      expect(inline('**keep away [3]**'), [const MdSpan('keep away ', bold: true), const MdSpan('[3]', bold: true, citation: 3)]);
      final bullet = parseMarkdownLite('* Be careful [1]').single;
      expect(bullet.spans.last.citation, 1);
    });
  });

  group('sample answers', () {
    test('sample 1', () {
      final blocks = parseMarkdownLite(
        'If you see a snake near your house, you should take the following precautions:\n\n'
        '*   Keep a safe distance from the snake [2][5].\n'
        '*   Avoid putting your hands, fingers, or feet into holes or crevices [2].',
      );
      expect([for (final b in blocks) b.kind], [MdKind.paragraph, MdKind.bullet, MdKind.bullet]);
      expect([for (final b in blocks) b.gapBefore], [false, true, false]);
      expect(blocks[0].plain, 'If you see a snake near your house, you should take the following precautions:');
      expect(blocks[1].spans, [
        const MdSpan('Keep a safe distance from the snake '),
        const MdSpan('[2]', citation: 2),
        const MdSpan('[5]', citation: 5),
        const MdSpan('.'),
      ]);
      expect(blocks[2].plain, 'Avoid putting your hands, fingers, or feet into holes or crevices [2].');
      expect(blocks[2].spans.where((s) => s.citation != null).map((s) => s.citation), [2]);
    });

    test('sample 2', () {
      final blocks = parseMarkdownLite(
        'The "Big 4" venomous species are common in human settlements [4]. These species include:\n'
        "*   Russell's Viper (*Daboia russelii*) [4]\n"
        '*   Saw-scaled viper (*Echis carinatus*) [4] [2]',
      );
      expect([for (final b in blocks) b.kind], [MdKind.paragraph, MdKind.bullet, MdKind.bullet]);
      expect(blocks[0].spans.where((s) => s.citation == 4), hasLength(1));
      expect(blocks[0].plain, contains('"Big 4"'));
      expect(blocks[1].spans, [
        const MdSpan("Russell's Viper ("),
        const MdSpan('Daboia russelii', italic: true),
        const MdSpan(') '),
        const MdSpan('[4]', citation: 4),
      ]);
      expect(blocks[2].spans, [
        const MdSpan('Saw-scaled viper ('),
        const MdSpan('Echis carinatus', italic: true),
        const MdSpan(') '),
        const MdSpan('[4]', citation: 4),
        const MdSpan(' '),
        const MdSpan('[2]', citation: 2),
      ]);
    });
  });
}
