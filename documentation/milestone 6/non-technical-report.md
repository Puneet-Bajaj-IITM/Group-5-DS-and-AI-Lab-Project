# SerpentGuard: a plain-language report

SerpentGuard · Group 5 · IIT Madras DS and AI Lab, December 2026

## The problem

Snakebite kills far more people in India than official records show. A large national study, the Million Death Study,
estimated about 46,000 snakebite deaths in India in 2005, more than 20 times the official figure.

When a person meets a snake, the first question is simple: could this one be dangerous? Most people cannot tell. Some
panic and kill a harmless snake. Others walk up to a venomous one because they think it is harmless. Many Indian snakes
look alike, and the same species can look different as it grows, so even a clear photo is hard to read.

Knowing the snake matters for two reasons. It tells the person how careful to be. And after a bite, it helps the family
and the doctor, although it never replaces a doctor's own judgement.

## What the app does

SerpentGuard is an Android app. It works without an internet connection, so it can be used in a field or a village
with no signal. The optional Check online switch is off by default; when turned on, it uploads the photo to the project's Hugging Face Space for a check and falls back to the phone result if the check fails.

**It looks at a snake in three ways.** You can take a photo or pick one from the gallery, choose a short video, or point
the live camera at the snake. The app first checks whether there is a snake in the picture at all. If there is, it
draws a box around it and names the likeliest of 184 snake species found in India. India has more than 300 species, so
not every snake is covered.

**It gives one of three answers.**

- **Dangerous.** The snake may be one of the venomous species the World Health Organization lists as most important for
  bites, or a close relative.
- **Not on the WHO list, still keep away.** This does not mean the snake is safe.
- **Unknown, treat it as venomous.** The app is not sure, or the snake does not look like any species it knows. This
  answer is shown in red, the same as a dangerous snake.

If the app finds no snake, it says so in grey and adds that this does not mean the area is safe.

**It helps in an emergency.** An SOS button calls 112, 108 or 102 and sends your location by SMS to the contacts you have
saved. An "I've been bitten" screen gives first-aid do's and don'ts, such as keeping the bitten limb still and not
cutting the wound or tying a tight band.

**It answers questions.** Ask SerpentGuard answers questions offline and shows the sources it used. You can ask about
the snake you just photographed. A question about a bite brings up first aid and an SOS button straight away.

**It finds help without internet.** Nearby hospitals are saved on the phone and can be searched offline. A small
directory of rescuer, forest office and vet numbers, checked against official pages, can be searched by place, type
and distance. Vets are kept separate from help for people.

**It warns people nearby.** With nearby alerts switched on, a phone can send a short snake warning over Bluetooth to
other phones close by, again without internet.

**AniDex.** A separate tab lets children and adults scan everyday animals, such as pets, farm animals, birds and
insects, and collect cards about them. It knows 154 animals and 335 breeds. AniDex is for learning only. It does not
decide whether a snake is dangerous. If the photo shows a person or an object, or the app is not sure, it says "Unknown" and saves
nothing.

**Try it on the web.** A photo-only version of the snake check runs in a web browser at
[huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard](https://huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard).
It uses the same models and rules as the phone. Please do not upload photos of people.

## How to use it safely

- **Never handle a snake.** Do not go close, corner it, catch it or kill it to get a better photo. Stay at least 2
  metres (6 feet) away. A photo from a safe distance is enough.
- **The app can be wrong.** It can call a venomous snake harmless, and it can call a harmless snake dangerous. Treat
  every answer as a guide, not a fact.
- **After any bite, go to hospital, whatever the app says.** Do this even if the answer is "Not on the WHO list" or
  "No snake found". Every answer screen in the app says the same. The app does not diagnose a bite and does not give medical
  advice.
- **Call a trained rescuer** to move a snake out of a house or a farm. Use the directory in the app if you have no
  number.

## What it can and cannot do today

We tested the app on many thousands of photos it had never seen while it was being built. This is what we found, in
plain terms.

**What works.**

- On a fresh set of photos taken from an Indian snake website, which the app had never seen, it called 54 of 55
  medically important venomous snakes dangerous. It named the exact species correctly in roughly 6 photos out of 10.
- It rarely mistakes other things for a snake. On our test, about 1 non-snake photo in 20 was taken for a snake,
  while almost every real snake was kept.
- In video and on the live camera, the named species stays steady instead of jumping between answers.
- A photo took about two and a half seconds on the phone we tested in Milestone 5. A faster photo path is built, and its time on the phone is not measured yet.
- In one test, a Bluetooth warning sent from one phone reached a second phone within 10 seconds.

**What does not work yet.**

- **Safety is not yet proven.** We set a strict target for how often a venomous snake must be called dangerous. On the
  final test the app fell just short of it. After we changed the rules, it meets the target on practice photos, but a
  fresh test is needed before we can say it meets it for real.
- **Too many false alarms.** To catch more venomous snakes, the app now calls about one harmless snake in three
  "dangerous". That can mean a wasted hospital trip, or a harmless snake killed.
- **Video with no snake can still show "Dangerous".** In about three runs out of four on videos with no snake in them,
  the app still showed a dangerous warning at some point. We tried two fixes in this project and neither solved it.
- **It can miss a second snake.** When two snakes touch or overlap, the app often draws one box around both, or misses
  one. On real photos of touching snakes, it found every snake in only 1 photo out of 55. Every result carries a
  warning about this.
- **Species it was not trained on.** For snakes outside its list, the app should say "Unknown". It does in most cases,
  but about 1 photo in 12 of such snakes still got the name of a harmless species. In the other direction, about 1 in
  6 photos of species it does know now gets "Unknown".
- **Weaker on Indian photos.** Most of the photos the app learned from came from outside India. It names the species
  correctly less often on Indian photos, and India is where it will be used.
- **Rare snakes.** It is much better at common species than at species with only a few photos.
- **Testing is narrow.** Speed and memory were measured on one phone, a fairly recent Samsung. Cheaper phones,
  battery use and heat have not been tested. The app has not yet been tried by villagers, rescuers or forest staff in
  the field.
- **Chat answers can be wrong.** Answers are not checked when Safety check is off. English is the tested language,
  and the optional download needs about 2.6 GB of free storage. Chat speed has been measured on one phone.
- **Gaps in the help features.** The rescuer directory is small, about a dozen numbers, and we have not confirmed by
  calling that each one answers. Passing a warning on through a third phone has not been tested. Local-language names
  exist for only a few dangerous species and have not been checked by native speakers.
- **Size.** The app is large to download, mainly because of AniDex.

## Impact and what comes next

If it works well, SerpentGuard can help a family decide how careful to be, help a rescuer sort calls before driving
out, and put emergency numbers, hospitals and first-aid steps in one place that works without signal. It is a support
tool. It cannot replace antivenom, a hospital or a trained rescuer.

The next steps, in order of need:

1. **A fresh, sealed test** of the safety target, on photos nobody has used before.
2. **Real videos with no snake in them**, to teach the app not to raise false alarms on empty scenes.
3. **Better detection of several snakes** in one picture.
4. **Field trials** with forest staff, rescuers and village users, on the kinds of phones they actually own.
5. **A larger, verified rescuer directory** and local-language names checked by native speakers.

## The team

- Jayesh Bansal (team lead): the Android app, the live camera, AniDex.
- Vikas: the community review feature, the offline rescuer directory, the Bluetooth alerts.
- Puneet Bajaj (milestone lead for Milestones 2 to 5): the snake photo data, model training, the video steadiness rules, the safety rules, the web demo.
- Manas Rastogi: data exploration, the app's start screen and camera fixes, offline chat linked to camera results, a faster photo path, and speed and memory testing on the phone.

SerpentGuard was built as a course project in the IIT Madras Data Science and AI Lab. It is decision support only and
is not medical advice.
