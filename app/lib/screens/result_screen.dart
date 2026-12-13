import 'dart:async';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';

import '../app.dart';
import '../inference/image_ops.dart' show PixelBox;
import '../models/last_capture.dart';
import '../models/records.dart';
import '../models/species.dart';
import '../models/verdict.dart';
import '../services/classifier.dart';
import '../state/app_state.dart';
import '../ui/brand.dart';
import '../util/geo.dart';
import '../widgets/common.dart';
import 'first_aid_screen.dart';
import 'chat_screen.dart';

/// Shown with every snake result: on real photos of several snakes the app boxes all of them in only 1 of 55
/// (results/m6/detector/README.md), so it must not imply it found them all.
const missedSnakeNote =
    'The app can miss a snake that touches or hides behind another. If you see more, photograph each one on its own.';

class ResultScreen extends StatefulWidget {
  const ResultScreen({super.key, required this.identification, this.photoPath, this.sighting});

  /// A saved sighting reopened from the history list or the map.
  ResultScreen.saved(Sighting s, SpeciesCatalog catalog, {Key? key})
      : this(key: key, identification: s.toIdentification(catalog), photoPath: s.photoPath, sighting: s);

  final Identification identification;
  final String? photoPath;

  /// Set when this is a saved sighting, not a fresh result: it is not saved
  /// again and cannot be broadcast as a live alert.
  final Sighting? sighting;

  @override
  State<ResultScreen> createState() => _ResultScreenState();
}

class _ResultScreenState extends State<ResultScreen> {
  late Identification _id = widget.identification;

  bool get _saved => widget.sighting != null;

  @override
  void initState() {
    super.initState();
    if (_saved) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final state = context.read<AppState>();
      state.saveSighting(_id, photoPath: widget.photoPath);
      // The chat talks about this snake until the next capture.
      state.rememberCapture(_id, source: CaptureSource.photo, photoPath: widget.photoPath);
    });
  }

  Future<void> _sendAlert() async {
    final state = context.read<AppState>();
    final messenger = ScaffoldMessenger.of(context);
    final ok = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        icon: const Icon(Icons.campaign_rounded),
        title: const Text('Warn people nearby?'),
        content: Text(
          'Phones with SerpentGuard within about 100 m will see '
          '"${_id.topSpecies?.displayName ?? 'unidentified snake'} (${_id.verdict.title})" '
          'and its location, rounded to about 100 m, for the next hour.\n\n'
          'Your name and number are not shared.',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Send alert'),
          ),
        ],
      ),
    );
    if (ok != true) return;
    final msg = await state.sendAlert(_id);
    messenger.showSnackBar(SnackBar(content: Text(msg)));
  }

  Future<void> _pickDemoSpecies() async {
    final state = context.read<AppState>();
    final picked = await showModalBottomSheet<Species>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (_) => _SpeciesPicker(catalog: state.catalog),
    );
    if (picked == null || state.classifier is! DemoClassifier) return;
    setState(
      () => _id = (state.classifier as DemoClassifier).forSpecies(picked.id),
    );
    unawaited(state.rememberCapture(_id, source: CaptureSource.photo, photoPath: widget.photoPath));
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<AppState>();
    final text = Theme.of(context).textTheme;
    final scheme = Theme.of(context).colorScheme;
    final rescuers = s.contacts
        .where(
          (c) => c.kind == ContactKind.rescuer || c.kind == ContactKind.forest,
        )
        .toList();

    final sighting = widget.sighting;
    final worst = _id.mostSevere;
    final named = _id.verdict != Verdict.unknown;
    return Scaffold(
      appBar: AppBar(title: Text(_saved ? 'Saved result' : 'Result')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 32),
          children: [
            if (widget.photoPath != null &&
                File(widget.photoPath!).existsSync())
              _PhotoWithBox(path: widget.photoPath!, id: _id, saved: sighting?.result),
            if (_id.online)
              Padding(
                padding: const EdgeInsets.only(top: 10),
                child: Row(children: [
                  Icon(Icons.cloud_done_rounded, size: 18, color: scheme.primary),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text('Online check (Hugging Face): this photo was uploaded and checked on our server.',
                        style: text.bodySmall?.copyWith(color: scheme.onSurfaceVariant)),
                  ),
                ]),
              ),
            if (sighting != null) ...[
              const SizedBox(height: 10),
              Row(children: [
                Icon(Icons.history_rounded, size: 18, color: scheme.onSurfaceVariant),
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    'Identified ${formatAge(DateTime.now().difference(sighting.time))} · '
                    '${_dateTime(sighting.time)}'
                    '${sighting.location == null ? '' : ' · ${sighting.location}'}',
                    style: text.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
                  ),
                ),
              ]),
              if (sighting.result == null)
                Padding(
                  padding: const EdgeInsets.only(top: 4),
                  child: Text(
                    'Saved before the app kept full results: the percentages are not available.',
                    style: text.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
                  ),
                ),
            ],
            const SizedBox(height: 14),
            if (_id.isDemo) ...[const DemoBadge(), const SizedBox(height: 12)],
            VerdictBanner(verdict: worst.verdict, reason: worst.reason, snakeFound: _id.snakeFound),
            if (_id.others.isNotEmpty) ...[const SizedBox(height: 12), _SnakeList(id: _id)],
            const SizedBox(height: 16),
            SizedBox(
              width: double.infinity,
              child: OutlinedButton.icon(
                onPressed: () => Navigator.of(context).push(
                  MaterialPageRoute(
                    builder: (_) => ChatScreen(
                      capture: LastCapture.from(
                        _id,
                        source: CaptureSource.photo,
                        photoPath: widget.photoPath,
                        time: sighting?.time,
                      ),
                    ),
                  ),
                ),
                icon: const Icon(Icons.chat_bubble_outline_rounded),
                label: const Text('Ask about this snake'),
              ),
            ),
            const SizedBox(height: 16),
            if (worst.verdict.escalate) ...[
              EmergencyButton(
                label: 'Someone was bitten: get help',
                onPressed: () =>
                    openSos(context, bitten: true, identification: worst),
              ),
              const SizedBox(height: 10),
            ],
            if (worst.verdict == Verdict.notListed && rescuers.isNotEmpty)
              ...rescuers.map(
                (c) => Padding(
                  padding: const EdgeInsets.only(bottom: 10),
                  child: SizedBox(
                    width: double.infinity,
                    height: 52,
                    child: FilledButton.tonalIcon(
                      onPressed: () => s.sos.call(c.phone),
                      icon: const Icon(Icons.call_rounded),
                      label: Text(
                        'Call ${c.name} (${c.kind.label.toLowerCase()})',
                      ),
                    ),
                  ),
                ),
              ),
            if (worst.verdict == Verdict.notListed && rescuers.isEmpty)
              Padding(
                padding: const EdgeInsets.only(bottom: 10),
                child: Text(
                  'Tip: add a local snake rescuer or forest office in Contacts so you can '
                  'call them from here to move the snake safely.',
                  style: text.bodyMedium?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ),
            SizedBox(
              width: double.infinity,
              height: 52,
              child: OutlinedButton.icon(
                onPressed: _id.isDemo || !_id.snakeFound || _saved ? null : _sendAlert,
                icon: const Icon(Icons.campaign_outlined),
                label: Text(
                  _saved
                      ? 'Alerts are only for snakes seen now'
                      : _id.isDemo
                          ? 'Broadcast unavailable for demo results'
                          : 'Warn people nearby',
                ),
              ),
            ),
            SectionTitle(
              'Most likely species',
              trailing: _id.isDemo && !_saved
                  ? TextButton.icon(
                      onPressed: _pickDemoSpecies,
                      icon: const Icon(Icons.swap_horiz_rounded, size: 18),
                      label: const Text('Try another (demo)'),
                    )
                  : null,
            ),
            if (_id.genusFallback != null)
              Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: Text(
                  'Most likely genus: ${_id.genusFallback}'
                  '${_id.genusFallback!.whoListed ? ', which has species on the WHO list' : ''}',
                  style: text.bodyMedium?.copyWith(fontWeight: FontWeight.w600),
                ),
              ),
            if (!named && _id.snakeFound)
              Text(
                'Not sure which species this is. Treat it as venomous.',
                style: text.bodyMedium?.copyWith(color: scheme.onSurfaceVariant),
              ),
            if (named && _id.top.isNotEmpty) ...[
              _SpeciesRow(score: _id.top.first),
              if (_id.top.length > 1)
                ExpansionTile(
                  title: const Text('Other possibilities'),
                  tilePadding: EdgeInsets.zero,
                  childrenPadding: EdgeInsets.zero,
                  children: [for (final t in _id.top.skip(1)) _SpeciesRow(score: t)],
                ),
            ],
            if (_id.snakeFound) ...[
              const SizedBox(height: 8),
              Text(missedSnakeNote, style: text.bodySmall?.copyWith(color: scheme.onSurfaceVariant)),
            ],
            const SectionTitle('First aid'),
            OutlinedButton.icon(
              onPressed: () => Navigator.of(
                context,
              ).push(MaterialPageRoute(builder: (_) => const FirstAidScreen())),
              icon: const Icon(Icons.translate),
              label: const Text('Regional first-aid cards and offline audio'),
            ),
            Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'If someone is bitten, go to the nearest hospital with anti-snake '
                      'venom (ASV) straight away and call 108 or 112.',
                      style: text.bodyLarge?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      'The WHO first-aid passages will appear here once the team has '
                      'permission to include the guideline text.',
                      style: text.bodySmall?.copyWith(
                        color: scheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
            ),
            const SizedBox(height: 16),
            Text(
              'SerpentGuard is a student research project. It can be wrong, it does not '
              'diagnose bites and "not listed" never means a snake is safe.',
              style: text.bodySmall?.copyWith(color: scheme.onSurfaceVariant),
            ),
          ],
        ),
      ),
    );
  }
}

/// What a snake's box says: its top species and percentage, or no species
/// when the verdict is "could be dangerous".
String _snakeLabel(Identification id, [String lang = 'en']) {
  if (id.verdict == Verdict.unknown) return 'Snake · not sure';
  final top = id.top.firstOrNull;
  if (top == null) return 'Snake';
  final name = top.species.nameForLanguage(lang);
  return top.probability.isNaN ? name : '$name · ${(top.probability * 100).round()}%';
}

/// "N snakes in this photo", one row per snake with its label and verdict.
class _SnakeList extends StatelessWidget {
  const _SnakeList({required this.id});
  final Identification id;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final all = [id, for (final o in id.others) o.identification];
    return Card(
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 8),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('${all.length} snakes in this photo', style: text.titleMedium?.copyWith(fontWeight: FontWeight.w700)),
          const SizedBox(height: 4),
          for (final snake in all)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 4),
              child: Row(children: [
                Icon(Icons.crop_square_rounded, size: 18, color: VerdictStyle.of(snake.verdict).background),
                const SizedBox(width: 8),
                Expanded(child: Text(_snakeLabel(snake, snakeLanguageOf(context)))),
                Text(snake.verdict.title, style: const TextStyle(fontWeight: FontWeight.w700)),
              ]),
            ),
        ]),
      ),
    );
  }
}

class _SpeciesRow extends StatelessWidget {
  const _SpeciesRow({required this.score});
  final SpeciesScore score;

  @override
  Widget build(BuildContext context) {
    final sp = score.species;
    final scheme = Theme.of(context).colorScheme;
    // NaN: an old saved sighting that only kept the species.
    final known = !score.probability.isNaN;
    final pct = known ? (score.probability * 100).round() : 0;
    return Card(
      margin: const EdgeInsets.only(bottom: 8),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 12, 16, 14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    sp.nameForLanguage(snakeLanguageOf(context)),
                    style: const TextStyle(
                      fontWeight: FontWeight.w700,
                      fontSize: 16,
                    ),
                  ),
                ),
                if (known)
                  Text(
                    '$pct%',
                    style: const TextStyle(fontWeight: FontWeight.w700),
                  ),
              ],
            ),
            if (sp.commonName != null)
              Text(
                sp.name,
                style: TextStyle(
                  fontStyle: FontStyle.italic,
                  color: scheme.onSurfaceVariant,
                ),
              ),
            if (sp.regionalNames.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: Text(
                  sp.regionalNames.map((n) => '${n.name} (${n.latin})').join(' · '),
                  style: TextStyle(color: scheme.onSurfaceVariant, fontSize: 13),
                ),
              ),
            if (known) ...[
              const SizedBox(height: 8),
              ClipRRect(
                borderRadius: BorderRadius.circular(4),
                child: LinearProgressIndicator(
                  value: score.probability.clamp(0, 1),
                  minHeight: 6,
                  color: sp.dangerous ? const Color(0xFFB3261E) : scheme.primary,
                  backgroundColor: scheme.surfaceContainerHighest,
                ),
              ),
            ],
            const SizedBox(height: 8),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: [
                _Tag(sp.who.label, danger: sp.who != WhoCategory.notListed),
                if (sp.dangerous && sp.who == WhoCategory.notListed)
                  const _Tag('Venomous family', danger: true),
                _Tag(sp.family),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _Tag extends StatelessWidget {
  const _Tag(this.text, {this.danger = false});
  final String text;
  final bool danger;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
      decoration: BoxDecoration(
        color: danger ? scheme.errorContainer : scheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(6),
      ),
      child: Text(
        text,
        style: TextStyle(
          fontSize: 12,
          fontWeight: FontWeight.w600,
          color: danger ? scheme.onErrorContainer : scheme.onSurfaceVariant,
        ),
      ),
    );
  }
}

class _SpeciesPicker extends StatefulWidget {
  const _SpeciesPicker({required this.catalog});
  final SpeciesCatalog catalog;

  @override
  State<_SpeciesPicker> createState() => _SpeciesPickerState();
}

class _SpeciesPickerState extends State<_SpeciesPicker> {
  String _q = '';

  @override
  Widget build(BuildContext context) {
    final q = _q.toLowerCase();
    final list = widget.catalog.all
        .where(
          (s) =>
              q.isEmpty ||
              s.name.toLowerCase().contains(q) ||
              (s.commonName?.toLowerCase().contains(q) ?? false),
        )
        .toList();
    return SizedBox(
      height: MediaQuery.sizeOf(context).height * 0.75,
      child: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
            child: TextField(
              autofocus: true,
              decoration: const InputDecoration(
                prefixIcon: Icon(Icons.search),
                hintText: 'Search 184 species',
                border: OutlineInputBorder(),
              ),
              onChanged: (v) => setState(() => _q = v),
            ),
          ),
          Expanded(
            child: ListView.builder(
              itemCount: list.length,
              itemBuilder: (_, i) {
                final s = list[i];
                return ListTile(
                  title: Text(s.displayName),
                  subtitle: Text(s.commonName == null ? s.family : s.name),
                  trailing: s.dangerous
                      ? const Icon(
                          Icons.warning_amber_rounded,
                          color: Color(0xFFB3261E),
                        )
                      : null,
                  onTap: () => Navigator.pop(context, s),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}


/// The photo with every snake's box, each labelled with its own answer.
class _PhotoWithBox extends StatelessWidget {
  const _PhotoWithBox({required this.path, required this.id, this.saved});
  final String path;
  final Identification id;

  /// A saved sighting's box and photo size (a fresh result has [id.details]).
  final SavedResult? saved;

  @override
  Widget build(BuildContext context) {
    final d = id.details;
    final box = d?.gate.box ?? saved?.box;
    final w = d?.width ?? saved?.imageWidth, h = d?.height ?? saved?.imageHeight;
    final size = w == null || h == null ? null : Size(w.toDouble(), h.toDouble());
    final aspect = size == null ? 4 / 3 : (size.width / size.height).clamp(0.6, 1.9);
    OverlayBox overlay(PixelBox b, Identification snake, {bool main = false}) =>
        OverlayBox(
          b,
          VerdictStyle.of(snake.verdict).background,
          label: _snakeLabel(snake, snakeLanguageOf(context)),
          main: main,
        );
    return ClipRRect(
      borderRadius: BorderRadius.circular(22),
      child: ColoredBox(
        color: Brand.forest950,
        child: AspectRatio(
          aspectRatio: aspect.toDouble(),
          child: Stack(fit: StackFit.expand, children: [
            Image.file(File(path), fit: BoxFit.contain, cacheWidth: 1400),
            if (size != null && id.snakeFound)
              SnakeBoxesOverlay(
                imageSize: size,
                boxes: [
                  if (box != null) overlay(box, id, main: true),
                  for (final o in id.others) overlay(o.box, o.identification),
                ],
              ),
            if (!id.snakeFound)
              Align(
                alignment: Alignment.bottomCenter,
                child: Container(
                  margin: const EdgeInsets.all(10),
                  padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
                  decoration: BoxDecoration(color: Colors.black54, borderRadius: BorderRadius.circular(10)),
                  child: const Text('No snake found in this photo',
                      style: TextStyle(color: Colors.white, fontWeight: FontWeight.w700)),
                ),
              ),
          ]),
        ),
      ),
    );
  }
}

/// "27 Nov 2026, 18:05" in the phone's local time.
String _dateTime(DateTime t) {
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  final l = t.toLocal();
  String two(int v) => v.toString().padLeft(2, '0');
  return '${l.day} ${months[l.month - 1]} ${l.year}, ${two(l.hour)}:${two(l.minute)}';
}
