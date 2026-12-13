# SerpentGuard User Guide

SerpentGuard is an **offline-first Android app** for snake detection, species identification, and snakebite emergency response. It also includes **AniDex**, a separate on-device field guide for 154 common animals.

> [!CAUTION]
> **Safety first:** Never walk up to, corner, catch, or try to kill a snake to take a photo. Stay at least **2 metres (6 feet)** away and zoom in instead. If the app says **Unknown** or **No snake detected**, do **not** assume the snake is harmless or that the area is safe.

---

## 1. Quick Overview of the App

The bottom navigation bar has **six tabs**. A red **SOS** button stays visible on all secondary tabs for emergencies.

| Tab | What it is for |
|---|---|
| **Identify** | Scan a snake (Live Camera, Photo, Gallery, or Video), see recent local sightings, open **I'VE BEEN BITTEN**, or check nearby hospitals. |
| **Map** | View nearby hospitals and your saved snake sightings on a map. |
| **Alerts** | View and manage nearby Bluetooth snake alerts from other SerpentGuard phones. |
| **Contacts** | Save personal emergency contacts and search the offline directory of rescuers, forest offices, and vets. |
| **Community** | Capture and submit 1–3 views of an unclear snake for community review. |
| **AniDex** | Scan everyday animals (pets, farm animals, birds, wildlife, bugs) to build your personal animal collection. |

Open **Ask SerpentGuard** from the chat button on the **Identify** screen to ask questions offline.

---

## 2. Identifying a Snake (`Identify` tab)

Snake detection and species identification work offline, directly on your phone.

The optional **Check online (uploads the photo to Hugging Face)** switch is off by default. When on, it uploads the photo to the project's Hugging Face Space for a check. If there is no internet connection or the online check fails, the app shows the on-device result.

### Step-by-step: How to scan a snake
1. Open the **Identify** tab.
2. Choose one of the four scan options:
   - **Photo:** Opens your camera to take one still picture.
   - **Gallery:** Lets you pick an existing photo from your phone.
   - **Video:** Lets you pick a short video clip; SerpentGuard checks frames over time and shows a timeline of detections.
   - **Live camera:** Opens a **full-screen 9:16** live camera view:
     - A status banner at the top tells you whether it is looking for a snake, identifying one, or showing a verdict.
     - Colored bounding boxes appear directly over any detected snake.
     - Tap **Capture view (0/3)** to save **1 to 3** clear stills of the same snake, then tap **Review and share** to inspect or submit them for community review.

### Tips for a clear scan
- Keep at least **2 metres away**; use camera zoom if needed.
- Try to fit the **whole snake** (or at least the head and body) in the frame.
- Hold steady in good daylight — blurry or very dark photos are harder to identify.

### Example: Reading a Result Screen
When a snake is detected, SerpentGuard draws a box around the snake, shows the risk verdict banner at the top, lists the top matching species, and gives quick buttons for **SOS / First Aid** and **Nearby Alerts**.

### Ways to scan
1. **Live camera (9:16 full-screen):**
   - Opens a full-screen camera preview.
   - A status banner at the top reports whether the model is looking for a snake, identifying one, or showing a verdict.
   - A box is drawn only around a snake the app has confirmed, in its verdict colour with its name. While the app is still checking, the status bar says so and no box is drawn.
   - Tap **Capture view (0/3)** to save 1–3 clear stills of the same snake, then tap **Review and share** to inspect or submit them.
2. **Photo:** Take a single still photo with your camera.
3. **Gallery:** Pick an existing photo from your phone.
4. **Video:** Pick a short video clip to analyze across frames.
![Example SerpentGuard identification result screen on Android](milestone%206/evidence/vikas/two_phone_01_sender_result.png)


### What the verdicts mean

| Verdict | Color | What it means | What you should do |
|---|---|---|---|
| **Dangerous** | Red | The snake matches a medically important venomous species (WHO Category 1 or 2) or a close relative. | **Keep away.** If anyone is bitten, tap **I'VE BEEN BITTEN** / **SOS** and go to a hospital immediately. |
| **Could be dangerous (Unknown)** | Red | The model is not sure, or the snake looks unlike the 184 species it knows. | **Treat it as venomous.** Keep away and seek medical care immediately if bitten. |
| **Not on the WHO list** | Green / Caution | The likeliest match is not on the WHO medically important list. | **Still keep away.** Some unlisted snakes can still bite or cause harm; never handle it. |
| **No snake detected** | Grey | The snake-check model did not find a snake in the frame. | **Do not assume the area is safe.** Try a clearer, well-lit photo with the snake in full view. |

- **Recent sightings:** Your scans are saved **on your phone only**. Tap any past sighting to reopen its details, or tap **Clear** to remove them.

---

## 3. Emergency & Snakebite Response (`I'VE BEEN BITTEN` / `SOS`)

If someone has been bitten:
1. Tap **I'VE BEEN BITTEN** on the **Identify** tab, or tap the red **SOS** button on any other tab.
2. **Follow the first-aid Do's and Don'ts** shown on screen:
   - **Do:** Keep the person calm, immobilize the bitten limb, remove tight rings/watches, and get to a hospital with antivenom fast.
   - **Don't:** Do **not** cut the wound, suck out venom, apply a tight tourniquet, or use ice/herbal remedies.
3. **Call emergency services:** Tap to dial **112**, **108** (ambulance), or **102** using your phone's dialler.
4. **Find nearby hospitals:** Open **Emergency numbers & hospitals** to view nearby hospitals (saved offline from OpenStreetMap).
5. **Send an SOS SMS:** Send a pre-filled emergency message containing your **GPS coordinates, street address** (when available), and the **identified snake** to your saved Contacts.

---

## 4. Map, Nearby Alerts, Contacts & Community

### `Map` tab
- Shows nearby hospitals and your locally saved snake sightings. Map tiles are cached as you browse.

### `Alerts` tab (Nearby Bluetooth Alerts)
- Turn on **Nearby alerts** in the **Identify** header to broadcast and receive short **offline Bluetooth** warnings when a dangerous snake is spotted nearby (relayed up to 2 hops, expiring after 60 minutes).
- When a nearby phone sends an alert, you receive a notification and can view it in the **Alerts** tab:

| Received Alert Notification | Alerts Tab List |
|---|---|
| ![Received nearby snake alert notification](milestone%206/evidence/vikas/two_phone_02_received_notification.png) | ![Alerts tab listing active nearby snake alerts](milestone%206/evidence/vikas/two_phone_03_received_alert_list.png) |

### `Contacts` tab
- **Personal emergency contacts:** Add family or local emergency numbers so SOS SMS messages are ready in one tap.
- **Rescuer, Forest Office & Vet directory:** Search offline by **place/locality**, **type**, and **distance** (defaults to a 25 km radius). Veterinary contacts are kept separate from human snakebite help.

### `Community` tab
- If an AI result is unclear, capture **1–3 views** (via Photo or Live camera) and queue them for community review. Pending uploads sync automatically when you are back online.

---

## 5. AniDex (`AniDex` tab)

**AniDex** is an on-device animal field guide covering **154 common species** (pets, farm animals, birds, wildlife, reptiles & amphibians, aquatic animals, and bugs) and **335 breeds** across 17 domestic species.

### Step-by-step: How to use AniDex
1. Open the **AniDex** tab and tap **Photo** or **Gallery**.
   - *First-time note:* On your very first scan, the app loads (or downloads, if not bundled) the two on-device AniDex models. Subsequent scans run offline in under a second.
2. **If the animal is recognised:**
   - Its **AniDex Card** opens showing the common name, scientific name, group badge, IUCN conservation status (for wild animals), breed (if applicable) or subspecies, taxonomy, offline Wikipedia summary, and Wikipedia/GBIF links.
   - The species is added to your **caught** grid and progress bar (e.g., `12 / 154 caught`).
3. **If the photo is NOT in AniDex (e.g., a person, object, or unlisted animal):**
   - AniDex shows **Not in AniDex — Unknown or unclassified species** instead of guessing a random animal, and **does not** add it to your collection.
4. **Filter or reset:** Use the group chips (**All**, **Pet**, **Farm**, **Bird**, **Wild**, **Reptile & amphibian**, **Water**, **Bug**) to filter your grid, or tap **Clear AniDex** at the bottom to reset your saved collection.

> [!WARNING]
> **AniDex is for learning and fun only — it is NOT a snake safety check.** Even if AniDex recognises a snake, always use the **Identify** tab for SerpentGuard's venom and safety check, and stay at least 2 metres away.

---

## 6. Ask SerpentGuard (Chat)

**Ask SerpentGuard** answers questions about snakes offline using sources saved in the app. Open it with the chat
button on the **Identify** screen. On a photo result, tap **Ask about this snake**. After a video or live-camera
check, open the chat and it starts with that snake (your last capture). You can remove the capture from the
conversation.

1. **First time:** For answers written by the model, tap **Download the chat model (2.6 GB, Wi-Fi)**. It needs about
   **2.6 GB** of free storage. The download can resume if interrupted and is checked when complete. Without it, chat
   still answers with quoted extracts from its sources.
2. **Ask a question:** Type your question and send it. The answer normally appears as it is written. Tap a numbered
   source link, such as **[1]**, to open the source passage.
3. **After a bite:** A bite question shows first-aid cards and **Open SOS** at once. The red **Possible snakebite?**
   bar at the top of chat also opens SOS. Go to hospital after any bite.
4. **Check answers:** Open the chat history drawer and turn on **Safety check** to check answers before they appear.
   It is off by default. With it on, the answer appears when complete, and unsafe or unsupported text may be removed
   or replaced with source extracts.
5. **History:** Open the history drawer to return to a conversation or delete it. Conversations are saved on your
   phone only.

| Answer being written | Finished answer with its source links |
|---|---|
| ![Chat answer being written](milestone%206/evidence/manas/chat_streaming.png) | ![A finished answer with its source links](milestone%206/evidence/manas/chat_answer_sources.png) |

The model is small and can be wrong. When **Safety check** is off, answers are not checked. English is the tested
language, and chat timing has been measured on one phone. Read the sources and follow the emergency steps after a bite.
