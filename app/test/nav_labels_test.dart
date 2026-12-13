import 'dart:io';

import 'package:flutter/rendering.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:serpentguard/ui/brand.dart';

/// The six bottom tabs share a 384 dp phone's width (Galaxy S23 FE): no label may wrap onto a second line.
Future<void> _loadFont(String family, List<String> files) async {
  final loader = FontLoader(family);
  for (final file in files) {
    loader.addFont(Future.value(ByteData.view(File(file).readAsBytesSync().buffer)));
  }
  await loader.load();
}

void main() {
  const labels = ['Identify', 'Map', 'Alerts', 'Contacts', 'Community', 'AniDex'];

  setUpAll(() async {
    await _loadFont('Barlow', [
      'assets/fonts/Barlow-Regular.ttf',
      'assets/fonts/Barlow-SemiBold.ttf',
      'assets/fonts/Barlow-ExtraBold.ttf',
    ]);
    await _loadFont('BarlowCondensed', [
      'assets/fonts/BarlowCondensed-SemiBold.ttf',
      'assets/fonts/BarlowCondensed-Bold.ttf',
      'assets/fonts/BarlowCondensed-ExtraBold.ttf',
    ]);
  });

  for (final scale in [1.0, 1.3]) {
    testWidgets('tab labels stay on one line at text scale $scale', (tester) async {
      tester.view.physicalSize = const Size(1080, 2340);
      tester.view.devicePixelRatio = 1080 / 384;
      addTearDown(tester.view.reset);
      for (var selected = 0; selected < labels.length; selected++) {
        await tester.pumpWidget(
          MaterialApp(
            theme: Brand.theme(Brightness.light),
            home: MediaQuery(
              data: MediaQueryData(size: const Size(384, 832), textScaler: TextScaler.linear(scale)),
              child: Scaffold(
                bottomNavigationBar: MediaQuery.withClampedTextScaling(
                  maxScaleFactor: 1.1,
                  child: NavigationBar(
                    selectedIndex: selected,
                    destinations: [
                      for (final label in labels) NavigationDestination(icon: const Icon(Icons.circle), label: label),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        for (final label in labels) {
          final paragraph = tester.renderObject<RenderParagraph>(find.text(label).last);
          final lines = paragraph.getBoxesForSelection(TextSelection(baseOffset: 0, extentOffset: label.length));
          final tops = {for (final box in lines) box.top.round()};
          expect(tops.length, 1, reason: '"$label" wraps when tab $selected is selected');
        }
      }
    });
  }
}
