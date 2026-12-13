# SerpentGuard User Guide

SerpentGuard is an offline-first mobile app for **snake detection, species identification, and bite-emergency response**, paired with **AniDex**, an on-device field guide for common animals.

> [!CAUTION]
> **Safety first:** Never approach, corner, or attempt to catch or kill a snake to take a photo. Stay at least **2 metres (6 feet)** away. If a scan is uncertain or no snake is detected, do **not** assume the area is safe.

---

## 1. Navigation Overview

The bottom navigation bar has six tabs, and a red **SOS** button is available from all secondary tabs:

| Tab | Purpose |
|---|---|
| **Identify** | Identify snakes via Live Camera, Photo, Gallery, or Video; view recent local sightings; access **I'VE BEEN BITTEN** and hospitals. |
| **Map** | View nearby sightings and hospital locations. |
| **Alerts** | Receive and manage nearby snake alerts. |
| **Contacts** | Save emergency contacts for quick SOS messaging. |
| **Community** | Submit 1–3 views of an encounter for community voting/review when AI is uncertain. |
| **AniDex** | Scan common animals (154 species, 335 breeds) to collect cards and learn taxonomy. |

---

## 2. Identifying a Snake (`Identify`)

All snake detection and classification runs **on your phone** with no internet connection required.

### Ways to scan
1. **Live camera (9:16 full-screen):**
   - Opens a full-screen camera preview.
   - A status banner at the top reports whether the model is looking for a snake, identifying one, or showing a verdict.
   - A box is drawn only around a snake the app has confirmed, in its verdict colour with its name. While the app is still checking, the status bar says so and no box is drawn.
   - Tap **Capture view (0/3)** to save 1–3 clear stills of the same snake, then tap **Review and share** to inspect or submit them.
2. **Photo:** Take a single still photo with your camera.
3. **Gallery:** Pick an existing photo from your phone.
4. **Video:** Pick a short video clip to analyze across frames.

### Understanding the result
- **Verdict banner:** Indicates the risk level (e.g., venomous / medically important vs. non-venomous, or uncertain).
- **No snake detected:** Means the detector did not find a snake in the frame — it does **not** guarantee there is no snake nearby.
- **Recent sightings:** Saved locally on your device only. You can clear them anytime with **Clear**.

---

## 3. Emergency & Bite Response (`I'VE BEEN BITTEN` / `SOS`)

If someone has been bitten:
1. Tap **I'VE BEEN BITTEN** on the **Identify** tab, or tap the red **SOS** button from any other tab.
2. **Stay calm and immobilize** the bitten limb; follow the on-screen first-aid Do's and Don'ts (do not cut the wound, apply a tourniquet, or try to suck out venom).
3. Use the **Emergency numbers & hospitals** view to call local emergency services or locate nearby hospitals with antivenom/emergency care.
4. Share your GPS location (and snake identification, if available) with your saved **Contacts**.

---

## 4. Map, Alerts, Contacts & Community

- **Map:** Displays nearby hospitals and logged snake sightings.
- **Alerts:** Toggle **Nearby alerts** on the **Identify** header or open the **Alerts** tab to view active local warnings.
- **Contacts:** Add trusted phone numbers so SOS alerts can reach them quickly.
- **Community:** When an encounter is unclear, you can capture 1–3 views (via Photo or Live camera) and queue them for community review.

---

## 5. AniDex (`AniDex`)

The **AniDex** tab lets you scan everyday animals — pets, farm animals, birds, wildlife, reptiles/amphibians, aquatic life, and insects (**154 species** and **335 breeds**).

### How to use AniDex
1. Tap **Photo** or **Gallery** on the **AniDex** tab. (On first use, the on-device encoders are loaded or downloaded.)
2. If the photo matches one of the 154 catalog species with sufficient confidence, its card opens, showing:
   - Common name, scientific name, group badge, and IUCN conservation status (for wild species)
   - Breed prediction (for 17 domestic species with breeds) or known subspecies
   - Taxonomy, offline Wikipedia summary, and links to Wikipedia / GBIF
   - Your collection counter updates automatically.
3. **Unknown or unclassified subjects:** If you scan a person, an object, or a species not in the 154-animal catalog, AniDex displays **Not in AniDex** / **Unknown or unclassified species** and does **not** add it to your collection.
4. Use the group chips (**All**, **Pet**, **Farm**, **Bird**, **Wild**, **Reptile & amphibian**, **Water**, **Bug**) to filter your collection, or **Clear AniDex** at the bottom to reset saved catches.

> [!WARNING]
> **AniDex is not a snake safety check.** Even if AniDex recognises a snake, always use the **Identify** tab for SerpentGuard's venom and safety assessment, and keep at least 2 metres away.
