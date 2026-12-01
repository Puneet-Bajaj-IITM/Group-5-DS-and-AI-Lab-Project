## What this does

SerpentGuard looks at a photo of a snake seen in India and says whether it may be **dangerous**. It runs the same
models as the SerpentGuard phone app, which works offline on the phone. Here they run on a small server instead.

For each photo it:

1. checks that there is a snake in the photo at all;
2. finds the snake and crops to it (the red box on the result);
3. names the 3 most likely of the 184 Indian species it knows, with how sure it is of each;
4. gives one verdict, using the WHO list of medically important snakes.

## How to take a good photo

- Keep a safe distance: **at least 2 metres**. Zoom in instead of walking closer. Never go near a snake for a photo.
- Get the **whole snake**, or at least the head and some of the body, in the frame.
- Hold still so the photo is **sharp**. Blurry photos give more wrong answers.
- Daylight is best.
- One snake per photo works best.

## What the verdicts mean

| Verdict | Meaning | What to do |
|---|---|---|
| **Dangerous** | The snake looks like a species on the WHO list of medically important snakes, or a close relative of one. | Keep away. If anyone is bitten, go to hospital now. |
| **Not on the WHO list** | The snake looks like a species that is not on the WHO list. | Still keep away. Do not try to handle it. Some snakes not on the list can still hurt you. |
| **Unknown** | The model cannot rule a dangerous snake out: the photo is unclear between species, or the snake does not look like any species it knows. | Treat it as venomous. Keep away. If anyone is bitten, go to hospital now. |
| **No snake found** | The model did not find a snake in the photo. | Try a closer, sharper photo with the whole snake in view. |

## Limits

- **This is not medical advice and cannot replace medical care.** If anyone is bitten, call **108** (ambulance,
  India) and go to the nearest hospital with antivenom. Do not wait for an app, and do not try to catch or kill
  the snake.
- **It can be wrong.** On our validation photos (17,151 photos it was not trained on) it called 98.8% of
  WHO-listed snakes "Dangerous". It leans towards caution on purpose: it also called about 1 in 3 harmless snakes
  (not WHO-listed, not vipers or cobra relatives) "Dangerous", and answered "Unknown" for about 1 in 6 photos.
- **Accuracy drops** on blurry, dark or very small snakes, on partly hidden snakes, and between close relatives
  that look alike.
- **Species it does not know** (outside its 184 species, or from outside India) may be named as the nearest
  species it knows. "Unknown" is meant to catch these, but it does not catch all of them.
- It cannot judge size, behaviour or whether a snake is alive, and it does not know where the photo was taken.

## Privacy

Photos are used only to give the answer and are not collected for training. Please do not upload photos of people.
