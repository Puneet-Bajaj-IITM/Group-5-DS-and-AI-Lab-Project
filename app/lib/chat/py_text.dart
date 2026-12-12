/// Small helpers that make Dart text handling agree with Python's, because the chat rules are ported from the
/// Python reference (src/serpentguard/rag) and must give the same tokens, matches and numbers.
library;

import 'dart:math' as math;

const _wordClass = r'\p{L}\p{N}_';
// Python's \s also covers U+001C-001F and U+0085, and does not cover U+FEFF.
const _spaceOutside = r'(?:(?!\uFEFF)\s|[\x1c-\x1f\x85])';
const _spaceInside = r'\s\x1c-\x1f\x85';
const _boundary = '(?:(?<=[$_wordClass])(?![$_wordClass])|(?<![$_wordClass])(?=[$_wordClass]))';

/// Rewrites a Python `re` pattern for Dart's unicode mode so that `\b`, `\w` and `\d` mean what they mean in
/// Python for `str` patterns (Unicode letters and digits, not ASCII only).
String pyPattern(String pattern, {bool ignoreCase = false}) {
  final out = StringBuffer();
  var inClass = false;
  for (var i = 0; i < pattern.length; i++) {
    final c = pattern[i];
    if (c == r'\') {
      if (i + 1 >= pattern.length) {
        out.write(c);
        break;
      }
      final next = pattern[++i];
      switch (next) {
        case 'b' when !inClass:
          out.write(_boundary);
        case 'w':
          out.write(inClass ? _wordClass : '[$_wordClass]');
        case 'W' when !inClass:
          out.write('[^$_wordClass]');
        case 'd':
          out.write(r'\p{Nd}');
        case 's':
          out.write(inClass ? _spaceInside : _spaceOutside);
        default:
          out.write('\\$next');
      }
      continue;
    }
    if (inClass) {
      if (c == ']') inClass = false;
    } else if (ignoreCase && (c == 'i' || c == 'I')) {
      // Python's re.I also matches the dotless and dotted Turkish i; Dart's does not.
      out.write('[iI\u0131\u0130]');
      continue;
    } else if (c == '.') {
      // Python\'s "." excludes only \n.
      out.write(r'[^\n]');
      continue;
    } else if (c == '[') {
      inClass = true;
      out.write(c);
      if (i + 1 < pattern.length && pattern[i + 1] == '^') {
        out.write('^');
        i++;
      }
      continue;
    }
    out.write(c);
  }
  return out.toString();
}

/// A Python-compatible regular expression (`re.I` is [ignoreCase]).
RegExp pyRegExp(String pattern, {bool ignoreCase = false}) =>
    RegExp(pyPattern(pattern, ignoreCase: ignoreCase), unicode: true, caseSensitive: !ignoreCase);

final _alnum = RegExp(r'^[\p{L}\p{N}]$', unicode: true);
final _isDigits = RegExp(r'^[\p{Nd}²³¹⁰-⁹₀-₉]+$', unicode: true);

/// Python's `str.isalnum()` for one character (letters and numbers; combining marks are not alphanumeric).
bool pyIsAlnum(int rune) {
  if (rune < 128) {
    return (rune >= 48 && rune <= 57) || (rune >= 65 && rune <= 90) || (rune >= 97 && rune <= 122);
  }
  return _alnum.hasMatch(String.fromCharCode(rune));
}

/// Python's `str.isdigit()` for a whole word.
bool pyIsDigit(String word) => word.isNotEmpty && _isDigits.hasMatch(word);

/// Python's `str.lower()` for the characters Dart handles differently: U+0130 becomes "i" plus a combining dot.
String pyLower(String text) => text.replaceAll('\u0130', 'i\u0307').toLowerCase();

/// Length in code points, like Python's `len`.
int pyLen(String text) => text.runes.length;

/// `text[:n]` by code points, like Python.
String pyHead(String text, int n) {
  if (text.length <= n) return text;
  final runes = text.runes;
  return runes.length <= n ? text : String.fromCharCodes(runes.take(n));
}

/// `items[-n:]`, like Python.
List<T> pyTail<T>(List<T> items, int n) => items.length <= n ? List<T>.of(items) : items.sublist(items.length - n);

/// `text.strip(chars)`: removes the given characters from both ends.
String pyStripChars(String text, String chars) {
  var start = 0;
  var end = text.length;
  while (start < end && chars.contains(text[start])) {
    start++;
  }
  while (end > start && chars.contains(text[end - 1])) {
    end--;
  }
  return text.substring(start, end);
}

/// Python's `str.isspace()` for one UTF-16 code unit.
bool pyIsSpace(int unit) =>
    (unit >= 9 && unit <= 13) ||
    (unit >= 0x1c && unit <= 0x20) ||
    unit == 0x85 ||
    unit == 0xA0 ||
    unit == 0x1680 ||
    (unit >= 0x2000 && unit <= 0x200A) ||
    unit == 0x2028 ||
    unit == 0x2029 ||
    unit == 0x202F ||
    unit == 0x205F ||
    unit == 0x3000;

/// `str.split()` with no argument: splits on runs of whitespace and drops empty parts.
List<String> pySplit(String text) {
  final parts = <String>[];
  var start = -1;
  for (var i = 0; i < text.length; i++) {
    if (pyIsSpace(text.codeUnitAt(i))) {
      if (start >= 0) parts.add(text.substring(start, i));
      start = -1;
    } else if (start < 0) {
      start = i;
    }
  }
  if (start >= 0) parts.add(text.substring(start));
  return parts;
}

/// `str.strip()` / `str.rstrip()`: Dart's trim differs on U+001C-001F and U+FEFF.
String pyStrip(String text, {bool left = true}) {
  var start = 0;
  var end = text.length;
  if (left) {
    while (start < end && pyIsSpace(text.codeUnitAt(start))) {
      start++;
    }
  }
  while (end > start && pyIsSpace(text.codeUnitAt(end - 1))) {
    end--;
  }
  return text.substring(start, end);
}

final _decimal = RegExp(r'^\p{Nd}$', unicode: true);

/// `int(text)` for a string of Unicode decimal digits (Python accepts [१] as 1). Digits sit in runs of ten
/// starting at zero, so a digit's value is its distance from the start of its run, modulo ten.
int pyParseDigits(String text) {
  var value = 0;
  for (final rune in text.runes) {
    var back = 0;
    while (_decimal.hasMatch(String.fromCharCode(rune - back - 1))) {
      back++;
    }
    value = value * 10 + back % 10;
  }
  return value;
}

/// Python's `round(x, digits)` for a double. Exact ties go to the even digit (banker's rounding) like Python.
double pyRound(double x, int digits) {
  if (x.isNaN || x.isInfinite) return x;
  final factor = math.pow(10, digits).toDouble();
  final scaled = x * factor;
  final floor = scaled.floorToDouble();
  final diff = scaled - floor;
  // A real tie needs x to be exactly representable as k/2^m with the remainder exactly one half.
  if (diff == 0.5 && (x * 8).roundToDouble() == x * 8 && digits == 2) {
    return (floor % 2 == 0 ? floor : floor + 1) / factor;
  }
  return double.parse(x.toStringAsFixed(digits));
}

/// Python's `f"{x:.2f}"`.
String pyFixed2(double x) => pyRound(x, 2).toStringAsFixed(2);
