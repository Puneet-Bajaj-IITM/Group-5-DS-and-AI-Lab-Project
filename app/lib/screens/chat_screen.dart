import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:url_launcher/url_launcher.dart';

import '../app.dart';
import '../chat/chat_engine.dart';
import '../chat/chat_mode.dart';
import '../chat/markdown_lite.dart';
import '../chat/model_manager.dart';
import '../models/chat.dart';
import '../models/last_capture.dart';
import '../state/app_state.dart';
import '../util/geo.dart';
import 'first_aid_screen.dart';

/// Chat that runs on the phone. With no [capture] it talks about the snake captured last (from [AppState]).
class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key, this.capture, this.engine});

  /// The snake to talk about, when the screen is opened from a result.
  final LastCapture? capture;

  /// For tests; the app uses the shared engine.
  final ChatEngine? engine;

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  static const _historyKey = 'chat_history_v1';
  final _input = TextEditingController();
  final _scroll = ScrollController();
  final _focus = FocusNode();
  final _scaffold = GlobalKey<ScaffoldState>();
  SharedPreferences? _preferences;
  final List<ChatConversation> _history = [];
  late ChatConversation _conversation;
  late final ChatEngine _engine = widget.engine ?? ChatEngine.shared;
  Future<void> _writes = Future.value();
  bool _storageError = false;
  bool _ready = false;
  bool _showLatest = false;
  final _partialTimers = <Timer>{};
  bool _prepared = false;
  bool _modelWasReady = false;

  /// The snake a new chat is about: the one passed in, else the last capture.
  LastCapture? _defaultCapture() {
    if (widget.capture != null) return widget.capture;
    try {
      return context.read<AppState>().lastCapture;
    } on ProviderNotFoundException {
      return null;
    }
  }

  ChatConversation _newConversation() {
    final capture = _defaultCapture();
    return ChatConversation(
      capture: capture,
      identification: capture?.toIdentification(),
      context: capture?.summary(),
    );
  }

  @override
  void initState() {
    super.initState();
    _conversation = _newConversation();
    _engine.addListener(_refresh);
    _engine.prepare().then((_) {
      if (!mounted) return;
      _prepared = true;
      _modelWasReady = _engine.models.ready;
      // Load the model now, so the first question does not wait for it.
      _engine.warmUp();
    });
    _input.addListener(_refresh);
    _scroll.addListener(_onScroll);
    _loadHistory();
  }

  Future<void> _loadHistory() async {
    try {
      _preferences = await SharedPreferences.getInstance();
      final saved = _preferences!.getString(_historyKey);
      if (saved != null) {
        for (final item in jsonDecode(saved) as List) {
          try {
            final conversation = ChatConversation.fromJson(
              item as Map<String, dynamic>,
            );
            if (conversation.messages.isNotEmpty) _history.add(conversation);
          } on FormatException {
            _storageError = true;
          } on TypeError {
            _storageError = true;
          }
        }
      }
    } catch (_) {
      _storageError = true;
    }
    if (!mounted) return;
    setState(() => _ready = true);
  }

  void _refresh() {
    if (!mounted) return;
    // The model just finished downloading (or was copied in): load it now as well.
    if (_prepared && !_modelWasReady && _engine.models.ready) {
      _modelWasReady = true;
      _engine.warmUp();
    }
    setState(() {});
  }

  void _onScroll() {
    final show =
        _scroll.hasClients &&
        _scroll.position.maxScrollExtent - _scroll.position.pixels > 150;
    if (show != _showLatest) setState(() => _showLatest = show);
  }

  Future<void> _save() {
    final saved = jsonEncode(
      _history.map((conversation) => conversation.toJson()).toList(),
    );
    _writes = _writes.then((_) async {
      if (_preferences == null) return;
      try {
        final ok = await _preferences!.setString(_historyKey, saved);
        if (!ok) throw StateError('History could not be saved.');
      } catch (_) {
        _storageError = true;
        _refresh();
      }
    });
    return _writes;
  }

  void _send() {
    final question = _input.text.trim();
    if (question.isEmpty || !_ready || _conversation.sending) return;
    final turn = ChatTurn(
      question: question,
      identification: _conversation.identification == null
          ? null
          : Map.of(_conversation.identification!),
      history: _conversation.recentHistory(),
    );
    setState(() {
      _conversation.messages.add(turn);
      _conversation.updated = DateTime.now();
      _history.removeWhere((item) => item.id == _conversation.id);
      _history.insert(0, _conversation);
      _input.clear();
    });
    _request(_conversation, turn);
    _jumpToLatest();
  }

  Future<void> _request(ChatConversation conversation, ChatTurn turn) async {
    if (conversation.sending || conversation.deleted) return;
    turn.sending = true;
    turn.error = null;
    turn.stage = 'Starting…';
    turn.partial = null;
    _refresh();
    await _save();
    // The text arrives faster than it is worth drawing: rebuild at most every 50 ms.
    const every = Duration(milliseconds: 50);
    var lastDraw = DateTime.fromMillisecondsSinceEpoch(0);
    Timer? pending;
    void draw() {
      if (pending != null) _partialTimers.remove(pending);
      pending = null;
      if (!mounted) return;
      lastDraw = DateTime.now();
      if (conversation.deleted) return;
      _refresh();
      if (mounted && identical(_conversation, conversation) && !_showLatest) _followText();
    }

    try {
      if (conversation.deleted) return;
      final reply = await _engine.answer(
        turn.question,
        history: turn.history,
        identification: turn.identification,
        onStatus: (status) {
          turn.stage = status;
          _refresh();
        },
        onPartial: (text) {
          if (!mounted || conversation.deleted) return;
          turn.partial = text;
          if (pending != null) return;
          final wait = every - DateTime.now().difference(lastDraw);
          if (wait <= Duration.zero) {
            draw();
          } else {
            pending = Timer(wait, draw);
            _partialTimers.add(pending!);
          }
        },
      );
      if (conversation.deleted) return;
      turn.reply = reply;
      // A bite: the chat switches to First aid, where the next questions stay on what to do now.
      if (reply.route == 'emergency' && _engine.mode != ChatMode.firstAid) {
        unawaited(_engine.setMode(ChatMode.firstAid));
      }
    } catch (_) {
      turn.error = 'The question could not be answered on this phone. Please retry.';
    } finally {
      if (pending != null) {
        pending!.cancel();
        _partialTimers.remove(pending);
      }
      turn.sending = false;
      turn.stage = null;
      turn.partial = null;
      if (!conversation.deleted) {
        _refresh();
        await _save();
        if (mounted && identical(_conversation, conversation) && !_showLatest) {
          _jumpToLatest();
        }
      }
    }
  }

  /// Keeps the end of a growing answer in view (no animation, it would lag behind the text).
  void _followText() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients && !_showLatest) {
        _scroll.jumpTo(_scroll.position.maxScrollExtent);
      }
    });
  }

  void _jumpToLatest() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 250),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _removeCapture() {
    setState(() {
      _conversation.capture = null;
      _conversation.context = null;
      _conversation.identification = null;
    });
    if (_conversation.messages.isNotEmpty) _save();
  }

  void _newChat() {
    setState(() {
      _conversation = _newConversation();
      _input.clear();
    });
  }

  Future<void> _delete(ChatConversation conversation) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Delete conversation?'),
        content: const Text('This removes the conversation from this device.'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () => Navigator.pop(context, true),
            child: const Text('Delete'),
          ),
        ],
      ),
    );
    if (confirmed != true || !mounted) return;
    setState(() {
      conversation.deleted = true;
      _history.removeWhere((item) => item.id == conversation.id);
      if (_conversation.id == conversation.id) {
        _conversation = _newConversation();
        _input.clear();
      }
    });
    await _save();
  }

  Future<void> _openSource(Map<String, dynamic> source) async {
    final url = Uri.tryParse(
      (source['url'] ?? source['source_url'] ?? '') as String,
    );
    if (url == null ||
        !['http', 'https'].contains(url.scheme) ||
        !url.hasAuthority) {
      return;
    }
    try {
      final opened = await launchUrl(url, mode: LaunchMode.externalApplication);
      if (!opened) throw StateError('No browser available');
    } catch (_) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Could not open this source.')),
        );
      }
    }
  }

  void _showSource(Map<String, dynamic> source) {
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      builder: (context) => SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 24),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                source['source_name'] as String? ?? 'Source',
                style: Theme.of(context).textTheme.titleLarge,
              ),
              const SizedBox(height: 12),
              if (source['section'] != null) Text(source['section'] as String),
              if (source['page'] != null) Text('Page ${source['page']}'),
              if (source['published'] != null)
                Text('Published ${source['published']}'),
              const SizedBox(height: 16),
              FilledButton.icon(
                onPressed: () => _openSource(source),
                icon: const Icon(Icons.open_in_new),
                label: const Text('Open original source'),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _answerText(ChatReply reply) =>
      SelectionArea(child: _markdown(reply.answer, citations: reply.citations));

  /// The answer's Markdown (see markdown_lite.dart) as widgets. With [citations] the `[n]` markers that match a
  /// source are tappable; without them (while the answer is still being written) they stay plain text.
  Widget _markdown(String text, {List<Map<String, dynamic>>? citations}) {
    final theme = Theme.of(context);
    final base = theme.textTheme.bodyLarge?.copyWith(height: 1.5);
    final blocks = parseMarkdownLite(text);

    InlineSpan span(MdSpan part, TextStyle? style) {
      final shown = style?.copyWith(
        fontWeight: part.bold ? FontWeight.w700 : null,
        fontStyle: part.italic ? FontStyle.italic : null,
        fontFamily: part.code ? 'monospace' : null,
        backgroundColor: part.code ? theme.colorScheme.surfaceContainerHighest : null,
      );
      final n = part.citation;
      if (n != null && citations != null) {
        final sources = citations.where((source) => source['n'].toString() == '$n');
        if (sources.isNotEmpty) {
          final source = sources.first;
          return WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: InkWell(
              onTap: () => _showSource(source),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 8),
                child: Text(
                  part.text,
                  style: TextStyle(color: theme.colorScheme.primary, fontWeight: FontWeight.w700),
                ),
              ),
            ),
          );
        }
      }
      return TextSpan(text: part.text, style: shown);
    }

    Widget line(MdBlock block) {
      var style = base;
      if (block.kind == MdKind.heading) {
        final size = (base?.fontSize ?? 16) + switch (block.level) { 1 => 4.0, 2 => 2.0, _ => 1.0 };
        style = base?.copyWith(fontSize: size, fontWeight: FontWeight.w700);
      }
      final rich = Text.rich(TextSpan(children: [for (final part in block.spans) span(part, style)]), style: style);
      if (block.kind != MdKind.bullet && block.kind != MdKind.numbered) return rich;
      return Padding(
        padding: EdgeInsets.only(left: 6.0 + 16 * block.indent),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            SizedBox(
              width: block.kind == MdKind.bullet ? 18 : 28,
              child: Text(block.kind == MdKind.bullet ? '\u2022' : block.marker, style: base),
            ),
            Expanded(child: rich),
          ],
        ),
      );
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (var i = 0; i < blocks.length; i++)
          Padding(
            padding: EdgeInsets.only(top: i == 0 ? 0 : (blocks[i].gapBefore ? 10 : 2)),
            child: line(blocks[i]),
          ),
      ],
    );
  }

  Widget _reply(ChatTurn turn) {
    if (turn.sending) {
      final working = Row(
        children: [
          const SizedBox(
            width: 16,
            height: 16,
            child: CircularProgressIndicator(strokeWidth: 2),
          ),
          const SizedBox(width: 10),
          Expanded(child: Text(turn.stage ?? 'Preparing a reply…')),
        ],
      );
      final partial = turn.partial;
      if (partial == null || partial.isEmpty) return working;
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          _markdown(partial),
          const SizedBox(height: 12),
          working,
        ],
      );
    }
    final reply = turn.reply;
    if (reply == null) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(turn.error ?? 'This question has no saved answer.'),
          TextButton.icon(
            onPressed: _conversation.sending
                ? null
                : () => _request(_conversation, turn),
            icon: const Icon(Icons.refresh),
            label: const Text('Retry'),
          ),
        ],
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (reply.route == 'emergency')
          Wrap(
            spacing: 8,
            children: [
              FilledButton.icon(
                onPressed: () => openSos(context, bitten: true),
                icon: const Icon(Icons.emergency),
                label: const Text('Open SOS'),
              ),
              OutlinedButton.icon(
                onPressed: () => Navigator.of(context).push(
                  MaterialPageRoute(builder: (_) => const FirstAidScreen()),
                ),
                icon: const Icon(Icons.medical_services_outlined),
                label: const Text('First Aid'),
              ),
            ],
          ),
        for (final card in reply.cards)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 8),
            child: Card(
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      card['title'] as String? ?? 'Source extract',
                      style: Theme.of(context).textTheme.titleMedium,
                    ),
                    const SizedBox(height: 8),
                    SelectableText(card['text'] as String? ?? ''),
                    if (card['review_status'] == 'pending')
                      const Padding(
                        padding: EdgeInsets.only(top: 8),
                        child: Text('Source extract · App review pending'),
                      ),
                    TextButton(
                      onPressed: () => _showSource(card),
                      child: Text(
                        card['source_name'] as String? ?? 'View source',
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        if (reply.fallbackUsed)
          const Padding(
            padding: EdgeInsets.only(bottom: 8),
            child: Text('Showing extracts from the available sources.'),
          ),
        if (reply.answer.isNotEmpty) _answerText(reply),
        if (reply.citations.isNotEmpty)
          Card(
            margin: const EdgeInsets.only(top: 12),
            child: ExpansionTile(
              title: Text('Sources · ${reply.citations.length}'),
              children: [
                for (final source in reply.citations)
                  ListTile(
                    title: Text(source['source_name'] as String? ?? 'Source'),
                    trailing: const Icon(Icons.open_in_new, size: 18),
                    onTap: () => _showSource(source),
                  ),
              ],
            ),
          ),
        Align(
          alignment: Alignment.centerLeft,
          child: TextButton.icon(
            onPressed: () async {
              final text = [
                reply.answer,
                ...reply.cards.map((card) => card['text'] as String? ?? ''),
              ].where((text) => text.isNotEmpty).join('\n\n');
              await Clipboard.setData(ClipboardData(text: text));
            },
            icon: const Icon(Icons.copy_outlined, size: 18),
            label: const Text('Copy'),
          ),
        ),
      ],
    );
  }

  @override
  void dispose() {
    for (final timer in _partialTimers) {
      timer.cancel();
    }
    _partialTimers.clear();
    _input.removeListener(_refresh);
    _scroll.removeListener(_onScroll);
    _input.dispose();
    _scroll.dispose();
    _focus.dispose();
    _engine.removeListener(_refresh);
    // Give the model's memory back; it loads again (a few seconds) when the chat is opened next.
    _engine.unloadModel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final text = Theme.of(context).textTheme;
    final suggestions = [
      ...switch (_engine.mode) {
        ChatMode.ask => const [
          'I saw a snake near my house',
          'How can I prevent snakes entering my home?',
          'Tell me about a snake species',
        ],
        ChatMode.firstAid => const [
          'Someone was bitten — what now?',
          'What should I not do after a bite?',
          'Which signs to watch on the way to hospital?',
          'What should I tell the hospital?',
        ],
        ChatMode.learn => const [
          'What are the Big Four snakes?',
          'How do I tell a krait from a wolf snake?',
          'How do I keep snakes out of my home?',
          'Is it legal to kill a snake in India?',
          'What are common snake myths in India?',
        ],
      },
      if (_conversation.capture != null) ...[
        'Is this snake dangerous? What should I do?',
        'Where does this snake live?',
      ] else if (_conversation.context != null)
        'Explain my identification result',
    ];
    return Scaffold(
      key: _scaffold,
      appBar: AppBar(
        title: const Text('Ask SerpentGuard'),
        actions: [
          IconButton(
            tooltip: 'Chat history',
            onPressed: () => _scaffold.currentState?.openEndDrawer(),
            icon: const Icon(Icons.history_rounded),
          ),
          IconButton(
            tooltip: 'New chat',
            onPressed: _newChat,
            icon: const Icon(Icons.edit_square),
          ),
        ],
      ),
      endDrawer: Drawer(
        child: SafeArea(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 20, 16, 12),
                child: Text(
                  'Chat history',
                  style: text.headlineSmall?.copyWith(
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
              Expanded(
                child: _history.isEmpty
                    ? const Center(child: Text('No conversations yet'))
                    : ListView.builder(
                        itemCount: _history.length,
                        itemBuilder: (context, index) {
                          final item = _history[index];
                          return ListTile(
                            leading: const Icon(
                              Icons.chat_bubble_outline_rounded,
                            ),
                            title: Text(
                              item.messages.first.question,
                              maxLines: 2,
                              overflow: TextOverflow.ellipsis,
                            ),
                            subtitle: Text(
                              MaterialLocalizations.of(context)
                                  .formatMediumDate(item.updated),
                            ),
                            trailing: IconButton(
                              tooltip: 'Delete conversation',
                              icon: const Icon(Icons.delete_outline),
                              onPressed: () => _delete(item),
                            ),
                            onTap: () {
                              setState(() {
                                _conversation = item;
                                _input.clear();
                              });
                              Navigator.pop(context);
                              _jumpToLatest();
                            },
                          );
                        },
                      ),
              ),
              const Divider(height: 1),
              SwitchListTile(
                title: const Text('Safety check'),
                subtitle: const Text(
                  'Off: answers appear as they are written. On: each answer is checked against the sources first and shown when complete.',
                ),
                value: _engine.safetyCheck,
                onChanged: _conversation.sending || _history.any((item) => item.sending)
                    ? null
                    : _engine.setSafetyCheck,
              ),
            ],
          ),
        ),
      ),
      body: SafeArea(
        child: Column(
          children: [
            Material(
              color: scheme.errorContainer,
              child: InkWell(
                onTap: () => openSos(context, bitten: true),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 10,
                  ),
                  child: Row(
                    children: [
                      Icon(
                        Icons.emergency_rounded,
                        color: scheme.onErrorContainer,
                      ),
                      const SizedBox(width: 10),
                      Expanded(
                        child: Text(
                          'Possible snakebite?',
                          style: TextStyle(
                            color: scheme.onErrorContainer,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                      Text(
                        'Open SOS',
                        style: TextStyle(
                          color: scheme.onErrorContainer,
                          fontWeight: FontWeight.w800,
                        ),
                      ),
                      Icon(Icons.chevron_right, color: scheme.onErrorContainer),
                    ],
                  ),
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
              child: SegmentedButton<ChatMode>(
                segments: [
                  for (final mode in ChatMode.values) ButtonSegment(value: mode, label: Text(mode.label)),
                ],
                selected: {_engine.mode},
                showSelectedIcon: false,
                expandedInsets: EdgeInsets.zero,
                style: SegmentedButton.styleFrom(visualDensity: VisualDensity.compact),
                onSelectionChanged: (selection) => _engine.setMode(selection.first),
              ),
            ),
            _ModelBanner(engine: _engine),
            if (_conversation.capture != null)
              _CaptureCard(
                capture: _conversation.capture!,
                title: widget.capture != null ? 'About this snake' : 'About your last capture',
                onRemove: _removeCapture,
              )
            else if (_conversation.context != null)
              Padding(
                padding: const EdgeInsets.fromLTRB(16, 12, 16, 0),
                child: Card(
                  child: ListTile(
                    leading: Icon(
                      Icons.center_focus_strong,
                      color: scheme.primary,
                    ),
                    title: const Text('Identification result'),
                    subtitle: Text(_conversation.context!),
                    trailing: TextButton(
                      onPressed: _removeCapture,
                      child: const Text("Don't use"),
                    ),
                  ),
                ),
              ),
            Expanded(
              child: Stack(
                children: [
                  if (_conversation.messages.isEmpty)
                    ListView(
                      padding: const EdgeInsets.all(20),
                      children: [
                        const SizedBox(height: 60),
                        CircleAvatar(
                          radius: 28,
                          backgroundColor: scheme.primaryContainer,
                          child: Icon(
                            Icons.chat_bubble_outline_rounded,
                            color: scheme.onPrimaryContainer,
                            size: 28,
                          ),
                        ),
                        const SizedBox(height: 20),
                        Text(
                          'What would you like to know?',
                          textAlign: TextAlign.center,
                          style: text.headlineSmall?.copyWith(
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        const SizedBox(height: 8),
                        Text(
                          'Ask about snakes and snake safety.',
                          textAlign: TextAlign.center,
                          style: text.bodyMedium?.copyWith(
                            color: scheme.onSurfaceVariant,
                          ),
                        ),
                        const SizedBox(height: 28),
                        ...suggestions.map(
                          (suggestion) => Padding(
                            padding: const EdgeInsets.only(bottom: 8),
                            child: Card(
                              child: ListTile(
                                title: Text(suggestion),
                                trailing: const Icon(
                                  Icons.arrow_outward_rounded,
                                  size: 18,
                                ),
                                onTap: () {
                                  _input.text = suggestion;
                                  _input.selection = TextSelection.collapsed(
                                    offset: suggestion.length,
                                  );
                                  _focus.requestFocus();
                                },
                              ),
                            ),
                          ),
                        ),
                      ],
                    )
                  else
                    ListView.builder(
                      controller: _scroll,
                      padding: const EdgeInsets.fromLTRB(16, 20, 16, 24),
                      itemCount: _conversation.messages.length,
                      itemBuilder: (context, index) => Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          Align(
                            alignment: Alignment.centerRight,
                            child: Container(
                              constraints: BoxConstraints(
                                maxWidth: MediaQuery.sizeOf(context).width * .8,
                              ),
                              padding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 12,
                              ),
                              decoration: BoxDecoration(
                                color: scheme.primaryContainer,
                                borderRadius: BorderRadius.circular(20),
                              ),
                              child: SelectableText(
                                _conversation.messages[index].question,
                                style: TextStyle(
                                  color: scheme.onPrimaryContainer,
                                ),
                              ),
                            ),
                          ),
                          const SizedBox(height: 16),
                          Row(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              CircleAvatar(
                                radius: 16,
                                backgroundColor: scheme.secondaryContainer,
                                child: Icon(
                                  Icons.chat_bubble_outline,
                                  size: 17,
                                  color: scheme.onSecondaryContainer,
                                ),
                              ),
                              const SizedBox(width: 10),
                              Expanded(
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      'SerpentGuard',
                                      style: text.titleSmall?.copyWith(
                                        fontWeight: FontWeight.w800,
                                      ),
                                    ),
                                    const SizedBox(height: 6),
                                    _reply(_conversation.messages[index]),
                                  ],
                                ),
                              ),
                            ],
                          ),
                          const SizedBox(height: 24),
                        ],
                      ),
                    ),
                  if (_showLatest && _conversation.messages.isNotEmpty)
                    Positioned(
                      bottom: 8,
                      right: 8,
                      child: FloatingActionButton.small(
                        onPressed: _jumpToLatest,
                        tooltip: 'Jump to latest',
                        child: const Icon(Icons.arrow_downward),
                      ),
                    ),
                ],
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
              child: Container(
                decoration: BoxDecoration(
                  color: scheme.surfaceContainerHigh,
                  borderRadius: BorderRadius.circular(26),
                ),
                padding: const EdgeInsets.fromLTRB(16, 4, 4, 4),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.end,
                  children: [
                    Expanded(
                      child: TextField(
                        controller: _input,
                        focusNode: _focus,
                        minLines: 1,
                        maxLines: 5,
                        inputFormatters: [
                          LengthLimitingTextInputFormatter(4000),
                        ],
                        textInputAction: TextInputAction.newline,
                        decoration: InputDecoration(
                          border: InputBorder.none,
                          hintText: _conversation.messages.isEmpty
                              ? 'Ask about snakes…'
                              : 'Ask a follow-up…',
                        ),
                      ),
                    ),
                    IconButton.filled(
                      tooltip: 'Send question',
                      onPressed:
                          _ready &&
                              !_conversation.sending &&
                              _input.text.trim().isNotEmpty
                          ? _send
                          : null,
                      icon: const Icon(Icons.arrow_upward_rounded),
                    ),
                  ],
                ),
              ),
            ),
            if (_storageError)
              const Padding(
                padding: EdgeInsets.fromLTRB(16, 0, 16, 8),
                child: Text(
                  'Conversation history could not be fully loaded or saved on this device.',
                ),
              ),
          ],
        ),
      ),
    );
  }
}

/// "About your last capture: NAME · VERDICT · TIME AGO", with the photo when there is one.
class _CaptureCard extends StatelessWidget {
  const _CaptureCard({required this.capture, required this.title, required this.onRemove});

  final LastCapture capture;
  final String title;
  final VoidCallback onRemove;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final photo = capture.photoPath;
    final hasPhoto = photo != null && File(photo).existsSync();
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 0),
      child: Card(
        child: ListTile(
          leading: hasPhoto
              ? ClipRRect(
                  borderRadius: BorderRadius.circular(8),
                  child: Image.file(
                    File(photo),
                    width: 48,
                    height: 48,
                    fit: BoxFit.cover,
                    cacheWidth: 96,
                    errorBuilder: (_, _, _) => Icon(Icons.center_focus_strong, color: scheme.primary),
                  ),
                )
              : Icon(Icons.center_focus_strong, color: scheme.primary),
          title: Text(title),
          subtitle: Text(capture.summary(age: formatAge(DateTime.now().difference(capture.time)))),
          trailing: TextButton(onPressed: onRemove, child: const Text("Don't use")),
        ),
      ),
    );
  }
}

/// Says whether answers come from the on-device model or from source extracts, and offers the model download.
class _ModelBanner extends StatelessWidget {
  const _ModelBanner({required this.engine});

  final ChatEngine engine;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final models = engine.models;
    final style = Theme.of(context).textTheme.bodySmall?.copyWith(color: scheme.onSurfaceVariant);
    Widget row(List<Widget> children) => Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
      child: Wrap(
        spacing: 8,
        runSpacing: 4,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: children,
      ),
    );
    switch (models.state) {
      case ModelState.checking:
        return const SizedBox.shrink();
      case ModelState.ready:
        return Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
          child: Text(engine.modeLine, style: style),
        );
      case ModelState.downloading:
      case ModelState.verifying:
        final verifying = models.state == ModelState.verifying;
        return Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 0),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              LinearProgressIndicator(value: verifying ? null : models.progress),
              const SizedBox(height: 4),
              Row(
                children: [
                  Expanded(
                    child: Text(
                      verifying
                          ? 'Checking the downloaded model…'
                          : 'Downloading the chat model… ${(models.progress * 100).floor()}% '
                                '(${(models.bytesDone / 1e9).toStringAsFixed(2)} of '
                                '${(models.expectedBytes / 1e9).toStringAsFixed(2)} GB). Keep the app open.',
                      style: style,
                    ),
                  ),
                  if (!verifying) TextButton(onPressed: models.cancel, child: const Text('Cancel')),
                ],
              ),
            ],
          ),
        );
      case ModelState.missing:
      case ModelState.failed:
        final resumable = models.bytesDone > 0;
        return row([
          Text(engine.modeLine, style: style),
          if (models.message != null) Text(models.message!, style: style?.copyWith(color: scheme.error)),
          TextButton.icon(
            onPressed: models.download,
            icon: const Icon(Icons.download_rounded, size: 18),
            label: Text(resumable ? 'Resume the download' : 'Download the chat model (2.6 GB, Wi-Fi)'),
          ),
        ]);
    }
  }
}
