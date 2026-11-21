import 'dart:convert';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:url_launcher/url_launcher.dart';

import '../app.dart';
import '../models/verdict.dart';
import '../models/chat.dart';
import '../services/chat_api.dart';
import 'first_aid_screen.dart';

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key, this.identification, this.api});

  final Identification? identification;
  final ChatApi? api;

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
  late final ChatApi _api;
  Future<void> _writes = Future.value();
  bool _storageError = false;
  bool _ready = false;
  bool _showLatest = false;

  @override
  void initState() {
    super.initState();
    _api = widget.api ?? ChatApi();
    final id = widget.identification;
    _conversation = ChatConversation(
      identification: id == null
          ? null
          : {
              'species_id': id.topSpecies?.id,
              'confidence': id.top.isEmpty ? null : id.top.first.probability,
              'verdict': id.verdict.title,
              'is_demo': id.isDemo,
            },
      context: id == null
          ? null
          : id.top.isEmpty
          ? 'Unidentified snake · ${id.verdict.title}'
          : '${id.top.first.species.displayName} · '
                '${(id.top.first.probability * 100).toStringAsFixed(0)}% · ${id.verdict.title}'
                '${id.isDemo ? ' · Demo' : ''}',
    );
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
    if (mounted) setState(() {});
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
    _refresh();
    await _save();
    try {
      if (conversation.deleted) return;
      final reply = await _api.send(conversation.id, turn);
      if (conversation.deleted) return;
      turn.reply = reply;
    } on ChatApiError catch (error) {
      turn.error = error.message;
    } catch (_) {
      turn.error = 'The question could not be sent. Please retry.';
    } finally {
      turn.sending = false;
      if (!conversation.deleted) {
        _refresh();
        await _save();
        if (mounted && identical(_conversation, conversation) && !_showLatest) {
          _jumpToLatest();
        }
      }
    }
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

  void _newChat() {
    setState(() {
      _conversation = ChatConversation();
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
        _conversation = ChatConversation();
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

  Widget _answerText(ChatReply reply) {
    final spans = <InlineSpan>[];
    final pattern = RegExp(r'\[(\d{1,2})\]');
    var end = 0;
    for (final match in pattern.allMatches(reply.answer)) {
      spans.add(TextSpan(text: reply.answer.substring(end, match.start)));
      final sources = reply.citations.where(
        (source) => source['n'].toString() == match.group(1),
      );
      if (sources.isEmpty) {
        spans.add(TextSpan(text: match.group(0)));
      } else {
        final source = sources.first;
        spans.add(
          WidgetSpan(
            alignment: PlaceholderAlignment.middle,
            child: InkWell(
              onTap: () => _showSource(source),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 8),
                child: Text(
                  match.group(0)!,
                  style: TextStyle(
                    color: Theme.of(context).colorScheme.primary,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ),
          ),
        );
      }
      end = match.end;
    }
    spans.add(TextSpan(text: reply.answer.substring(end)));
    return SelectionArea(
      child: Text.rich(
        TextSpan(children: spans),
        style: Theme.of(context).textTheme.bodyLarge?.copyWith(height: 1.5),
      ),
    );
  }

  Widget _reply(ChatTurn turn) {
    if (turn.sending) {
      return const Row(
        children: [
          SizedBox(
            width: 16,
            height: 16,
            child: CircularProgressIndicator(strokeWidth: 2),
          ),
          SizedBox(width: 10),
          Text('Preparing a reply…'),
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
    _input.removeListener(_refresh);
    _scroll.removeListener(_onScroll);
    _input.dispose();
    _scroll.dispose();
    _focus.dispose();
    if (widget.api == null) _api.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final text = Theme.of(context).textTheme;
    final suggestions = [
      'I saw a snake near my house',
      'How can I prevent snakes entering my home?',
      'Tell me about a snake species',
      if (_conversation.context != null) 'Explain my identification result',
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
            if (_conversation.context != null)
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
                    trailing: IconButton(
                      tooltip: 'Remove result',
                      icon: const Icon(Icons.close),
                      onPressed: () {
                        setState(() => _conversation.context = null);
                        _conversation.identification = null;
                        if (_conversation.messages.isNotEmpty) _save();
                      },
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
