/// What the chat is for right now. The mode changes which passages are retrieved and, when the safety check is off,
/// adds one line to the prompt. It never relaxes a safety rule: a bite question is always answered as first aid.
library;

enum ChatMode {
  /// Any question about snakes and snakebite: retrieval and prompts as they have always been.
  ask('ask', 'Ask'),

  /// What to do now: first aid, getting to hospital, warning signs. Leaves out drug and hospital-treatment detail.
  firstAid('first_aid', 'First aid'),

  /// Field-guide style: identifying snakes, keeping them away, the law, rescue, myths.
  learn('learn', 'Learn');

  const ChatMode(this.key, this.label);

  /// The value saved on the phone and written to the timing log.
  final String key;
  final String label;

  /// Topics added to the retrieval boosts, after the topics of the question itself.
  List<String> get topics => switch (this) {
    ChatMode.ask => const [],
    ChatMode.firstAid => const ['first_aid', 'referral', 'clinical_signs'],
    ChatMode.learn => const ['species_id', 'prevention', 'rescue_relocation', 'legal', 'epidemiology'],
  };

  /// Passages whose topics are all in this set are not retrieved (hospital treatment is not first aid).
  Set<String> get excludedOnlyTopics => switch (this) {
    ChatMode.firstAid => const {'antivenom', 'supportive_treatment', 'diagnosis_tests'},
    _ => const {},
  };

  /// The line added to the open (safety check off) prompt, before the sources.
  String? get promptLine => switch (this) {
    ChatMode.ask => null,
    ChatMode.firstAid =>
      'MODE: First aid. Lead with what to do now. In India call 108 or 112 for an ambulance and go to the nearest '
          'hospital that has antivenom.',
    ChatMode.learn => 'MODE: Learn. Explain simply, like a field guide, for someone in an Indian village or town.',
  };

  /// The mode saved under [key]; Ask when nothing valid is saved.
  static ChatMode fromKey(String? key) => values.firstWhere((mode) => mode.key == key, orElse: () => ChatMode.ask);

  /// A bite is first aid whatever was selected. Ask is left alone: a bite already gets the first-aid topics and the
  /// emergency note there, and its answers stay exactly as they were.
  ChatMode forQuestion({required bool emergency}) => emergency && this != ChatMode.ask ? ChatMode.firstAid : this;
}
