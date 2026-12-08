import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:serpentguard/models/records.dart';
import 'package:serpentguard/services/contact_directory.dart';
import 'package:serpentguard/services/store.dart';
import 'package:serpentguard/util/geo.dart';

class DirectoryBundle extends CachingAssetBundle {
  DirectoryBundle(this.content);
  final String content;
  @override
  Future<ByteData> load(String key) async =>
      ByteData.sublistView(Uint8List.fromList(utf8.encode(content)));
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  final raw = File('assets/contact_directory.json').readAsStringSync();
  final directory = ContactDirectory.fromJson(jsonDecode(raw) as Map<String, dynamic>);

  test('offline locality and kind search; unmapped helplines keep no distance', () {
    expect(directory.search(query: 'chennai', kind: ContactKind.veterinarian), hasLength(2));
    expect(directory.search(query: 'delhi').single.distanceM, isNull);
    expect(directory.search(query: 'unknown town'), isEmpty);
    expect(directory.search(query: 'Maharashtra Pune').single.contact.id, 'resq-pune');
  });

  test('Farrukhabad Forest Department office is searchable but not distance-ranked', () {
    final match = directory.search(query: 'Farrukhabad').single;
    expect(match.contact.id, 'dfo-farrukhabad');
    expect(match.contact.phone, '+915692241113');
    expect(match.distanceM, isNull);
    expect(directory.search(query: 'Farrukhabad',
        origin: const GeoPoint(27.39, 79.58), radiusKm: 25), isEmpty);
  });

  test('state forest helpline remains an undistanceable short code', () {
    final match = directory.search(query: 'statewide').single;
    expect(match.contact.id, 'upforest-helpline');
    expect(match.contact.phone, '1926');
    expect(match.distanceM, isNull);
  });

  test('nearest mapped centre first; radius never invents helpline points', () {
    const pune = GeoPoint(18.4949, 73.7652);
    expect(directory.search(origin: pune).first.contact.id, 'resq-pune');
    final nearby = directory.search(origin: pune, radiusKm: 25);
    expect(nearby, hasLength(1));
    expect(nearby.single.distanceM, lessThan(10));
    expect(directory.search(origin: const GeoPoint(28.6, 77.2), radiusKm: 25), isEmpty);
    expect(() => directory.search(radiusKm: 25), throwsArgumentError);
    expect(directory.contacts.every((c) => c.needsRecheck(DateTime(2027, 7, 1))), isTrue);
  });

  test('bundle repairs corrupt or tampered cache and survives reopen offline', () async {
    SharedPreferences.setMockInitialValues({'reviewed_contact_directory_v1': '{broken'});
    final store = await Store.open();
    final bundle = DirectoryBundle(raw);
    expect((await ContactDirectory.load(store, bundle: bundle)).contacts, hasLength(12));
    final tampered = jsonDecode(raw) as Map<String, dynamic>;
    (tampered['contacts'] as List).first['phone'] = '+919999999999';
    await store.writeMap('reviewed_contact_directory_v1', tampered);
    expect((await ContactDirectory.load(await Store.open(), bundle: bundle)).contacts.first.phone,
        '1926');
  });

  test('saved veterinary contacts retain their separate type', () {
    expect(Contact.fromJson(Contact(name: 'Animal hospital', phone: '+914425381366',
        kind: ContactKind.veterinarian).toJson()).kind, ContactKind.veterinarian);
  });
}
