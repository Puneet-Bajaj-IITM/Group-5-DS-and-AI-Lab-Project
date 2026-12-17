import 'package:material_ui/material_ui.dart';
import 'package:flutter_map/flutter_map.dart';
import 'package:latlong2/latlong.dart';
import 'package:provider/provider.dart';
import 'package:url_launcher/url_launcher.dart';

import '../models/records.dart';
import '../services/hospital_service.dart';
import '../state/app_state.dart';
import '../util/geo.dart';
import '../widgets/common.dart';
import 'result_screen.dart';

/// Map tiles are cached as you browse: areas you have looked at stay
/// available offline for 30 days (up to 300 MB). OpenStreetMap's tile policy
/// forbids bulk pre-downloading from its servers, so "download my district"
/// needs our own tile source (planned).
final _tileCache = BuiltInMapCachingProvider.getOrCreateInstance(
  maxCacheSize: 300 * 1024 * 1024,
  overrideFreshAge: const Duration(days: 30),
);

class MapScreen extends StatefulWidget {
  const MapScreen({super.key});

  @override
  State<MapScreen> createState() => _MapScreenState();
}

class _MapScreenState extends State<MapScreen> {
  final _map = MapController();
  bool _showHospitals = true, _showSightings = true, _showAlerts = true;
  bool _centredOnce = false;

  static const _india = LatLng(22.5, 79.0);

  LatLng _ll(GeoPoint p) => LatLng(p.lat, p.lon);

  @override
  Widget build(BuildContext context) {
    final s = context.watch<AppState>();
    final scheme = Theme.of(context).colorScheme;
    final me = s.position;
    if (me != null && !_centredOnce) {
      _centredOnce = true;
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _map.move(_ll(me), 14);
      });
    }

    final markers = <Marker>[
      if (_showHospitals)
        ...s.hospitals.map((h) => Marker(
              point: _ll(h.location),
              width: 38,
              height: 38,
              child: GestureDetector(
                onTap: () => _showHospitalSheet(context, s, h),
                child: Tooltip(
                  message: h.name,
                  child: _Pin(
                    icon: h.isSnakeCare ? Icons.medical_services_rounded : Icons.local_hospital_rounded,
                    color: h.isSnakeCare ? const Color(0xFF1B5E20) : const Color(0xFFD32F2F),
                  ),
                ),
              ),
            )),
      if (_showSightings)
        ...s.sightings.where((x) => x.location != null).map((x) {
          final st = VerdictStyle.of(x.verdict);
          return Marker(
            point: _ll(x.location!),
            width: 32,
            height: 32,
            child: GestureDetector(
              onTap: () => Navigator.of(context).push(MaterialPageRoute(
                builder: (_) => ResultScreen.saved(x, s.catalog),
              )),
              child: _Pin(icon: Icons.pest_control_rodent_outlined, color: st.background),
            ),
          );
        }),
      if (_showAlerts)
        ...s.alertBook.active(DateTime.now()).map((r) => Marker(
              point: _ll(r.alert.location),
              width: 40,
              height: 40,
              child: _Pin(
                icon: Icons.campaign_rounded,
                color: r.alert.verdict.warns
                    ? const Color(0xFFB3261E)
                    : const Color(0xFFE8A317),
              ),
            )),
      if (me != null)
        Marker(
          point: _ll(me),
          width: 24,
          height: 24,
          child: Container(
            decoration: BoxDecoration(
              color: const Color(0xFF1A73E8),
              shape: BoxShape.circle,
              border: Border.all(color: Colors.white, width: 3),
              boxShadow: const [BoxShadow(blurRadius: 6, color: Colors.black26)],
            ),
          ),
        ),
    ];

    return Scaffold(
      appBar: AppBar(title: const Text('Map')),
      body: Stack(children: [
        FlutterMap(
          mapController: _map,
          options: MapOptions(
            initialCenter: me == null ? _india : _ll(me),
            initialZoom: me == null ? 4.5 : 14,
            minZoom: 3,
            maxZoom: 18,
          ),
          children: [
            TileLayer(
              urlTemplate: 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
              userAgentPackageName: 'in.serpentguard.serpentguard',
              tileProvider: NetworkTileProvider(cachingProvider: _tileCache),
            ),
            if (me != null && s.accuracy != null)
              CircleLayer(circles: [
                CircleMarker(
                  point: _ll(me),
                  radius: s.accuracy!,
                  useRadiusInMeter: true,
                  color: const Color(0x221A73E8),
                  borderColor: const Color(0x661A73E8),
                  borderStrokeWidth: 1,
                ),
              ]),
            MarkerLayer(markers: markers),
            RichAttributionWidget(alignment: AttributionAlignment.bottomLeft, attributions: [
              TextSourceAttribution(
                'OpenStreetMap contributors',
                onTap: () => launchUrl(Uri.parse('https://openstreetmap.org/copyright')),
              ),
            ]),
          ],
        ),
        Positioned(
          left: 12,
          right: 12,
          top: 8,
          child: SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(children: [
              FilterChip(
                avatar: const Icon(Icons.local_hospital_rounded, size: 18),
                label: Text('Hospitals (${s.hospitals.length})'),
                selected: _showHospitals,
                onSelected: (v) => setState(() => _showHospitals = v),
              ),
              const SizedBox(width: 8),
              FilterChip(
                avatar: const Icon(Icons.history_rounded, size: 18),
                label: const Text('My sightings'),
                selected: _showSightings,
                onSelected: (v) => setState(() => _showSightings = v),
              ),
              const SizedBox(width: 8),
              FilterChip(
                avatar: const Icon(Icons.campaign_rounded, size: 18),
                label: const Text('Nearby alerts'),
                selected: _showAlerts,
                onSelected: (v) => setState(() => _showAlerts = v),
              ),
            ]),
          ),
        ),
        Positioned(
          left: 12,
          bottom: 72,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              if (s.hospitals.isNotEmpty) ...[
                FloatingActionButton.extended(
                  heroTag: 'hospital_nav',
                  backgroundColor: const Color(0xFFD32F2F),
                  foregroundColor: Colors.white,
                  icon: const Icon(Icons.directions_rounded),
                  label: const Text('Navigate to hospital'),
                  onPressed: () => _showHospitalListSheet(context, s),
                ),
                const SizedBox(height: 8),
              ],
              FloatingActionButton.small(
                heroTag: 'recentre',
                backgroundColor: scheme.surface,
                tooltip: 'Centre on me',
                onPressed: () async {
                  if (s.position == null) await s.refreshLocation();
                  if (s.position != null) _map.move(_ll(s.position!), 15);
                },
                child: const Icon(Icons.my_location_rounded),
              ),
            ],
          ),
        ),
      ]),
    );
  }

  void _showHospitalSheet(BuildContext context, AppState s, Hospital h) {
    final me = s.position;
    final dist = me == null ? null : formatDistance(distanceMeters(me, h.location));
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (context) => SafeArea(
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 4, 20, 20),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  Expanded(
                    child: Text(
                      h.name,
                      style: Theme.of(context).textTheme.titleLarge?.copyWith(fontWeight: FontWeight.w700),
                    ),
                  ),
                  if (dist != null)
                    Text(dist, style: const TextStyle(fontWeight: FontWeight.w700)),
                ],
              ),
              const SizedBox(height: 6),
              Wrap(
                spacing: 8,
                runSpacing: 6,
                children: [
                  Chip(
                    label: Text(
                      h.isSnakeCare
                          ? 'Snakebite / antivenom priority'
                          : h.isSpecialtyOnly
                          ? 'Specialty hospital'
                          : 'General hospital',
                    ),
                    backgroundColor: h.isSnakeCare ? const Color(0xFFD4F0D4) : null,
                  ),
                  if (h.emergency == true) const Chip(label: Text('24/7 Emergency')),
                ],
              ),
              if (h.address != null) ...[
                const SizedBox(height: 8),
                Text(h.address!),
              ],
              if (h.phone != null) ...[
                const SizedBox(height: 4),
                Text('Phone: ${h.phone!}'),
              ],
              const SizedBox(height: 12),
              Row(
                children: [
                  Expanded(
                    child: FilledButton.icon(
                      onPressed: () => s.sos.directions(h.location),
                      icon: const Icon(Icons.directions_rounded),
                      label: const Text('Navigate'),
                    ),
                  ),
                  if (h.phone != null) ...[
                    const SizedBox(width: 10),
                    OutlinedButton.icon(
                      onPressed: () => s.sos.call(h.phone!),
                      icon: const Icon(Icons.call_rounded),
                      label: const Text('Call'),
                    ),
                  ],
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }

  void _showHospitalListSheet(BuildContext context, AppState s) {
    final me = s.position;
    final ordered = me != null ? HospitalService.sortedByDistance(s.hospitals, me) : s.hospitals;
    showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      builder: (context) => SafeArea(
        child: ListView(
          shrinkWrap: true,
          padding: const EdgeInsets.fromLTRB(16, 4, 16, 20),
          children: [
            const Padding(
              padding: EdgeInsets.only(bottom: 8),
              child: Text(
                'Nearby hospitals (snake care first)',
                style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
              ),
            ),
            for (final h in ordered.take(15))
              Card(
                margin: const EdgeInsets.only(bottom: 8),
                child: ListTile(
                  leading: Icon(
                    h.isSnakeCare ? Icons.medical_services_rounded : Icons.local_hospital_rounded,
                    color: h.isSnakeCare ? const Color(0xFF1B5E20) : const Color(0xFFD32F2F),
                  ),
                  title: Text(h.name),
                  subtitle: Text([
                    if (h.isSnakeCare) 'Snakebite / antivenom priority',
                    if (me != null) formatDistance(distanceMeters(me, h.location)),
                    if (h.address != null) h.address!,
                  ].join(' · ')),
                  trailing: IconButton(
                    tooltip: 'Navigate',
                    icon: const Icon(Icons.directions_rounded),
                    onPressed: () => s.sos.directions(h.location),
                  ),
                  onTap: () {
                    Navigator.pop(context);
                    _map.move(_ll(h.location), 15);
                    _showHospitalSheet(context, s, h);
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _Pin extends StatelessWidget {
  const _Pin({required this.icon, required this.color});
  final IconData icon;
  final Color color;

  @override
  Widget build(BuildContext context) => Container(
        decoration: BoxDecoration(
          color: color,
          shape: BoxShape.circle,
          border: Border.all(color: Colors.white, width: 2),
          boxShadow: const [BoxShadow(blurRadius: 4, color: Colors.black26)],
        ),
        child: Icon(icon, color: Colors.white, size: 18),
      );
}
