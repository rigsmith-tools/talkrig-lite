<p align="center"><a href="https://rigsmith.itch.io/talkrig"><img src="images/lip-sync-blender-character-from-sound-file.gif" alt="A stone queen in Blender cracks open, opens her eyes and speaks a sentence with TalkRig" width="100%"></a><br><sub>Made with <b>TalkRig</b>, the full version. The face is TalkRig, stone and light are film work.</sub></p>

# How do you make a character blink and smile in Blender?

Give the face one shape key for each movement: one for each eyelid, one for the jaw, one for each corner of the mouth. **TalkRig Lite makes those five on your own character with one button, free.** By hand you sculpt each one, and the lids are the hard part.

<p align="center">
<a href="https://github.com/rigsmith-tools/talkrig-lite/releases/latest"><img src="images/button-lite.png" alt="Download TalkRig Lite, free" height="50"></a>
&nbsp;
<a href="https://rigsmith.itch.io/talkrig"><img src="images/button-full.png" alt="Get TalkRig, the full version" height="50"></a>
</p>

Blender 4.5 to 5.3. GPL-3.0-or-later. No account, no time limit, no watermark.

## Free, and yours to keep

- Finds skin, eyes, teeth and lashes on your mesh by itself.
- Makes five ordinary shape keys: blink left, blink right, jaw open, smile left, smile right.
- Takes the lid round the eyeball, and the panel tells you how much of the eye is still seen.
- Points, UVs, materials and weights stay as they are. **Remove** takes everything off again.
- The shapes are yours to keep, to animate and to sell with your character.

<p align="center"><img src="images/make-a-character-blink-and-smile-in-blender.gif" alt="A Blender character blinks, opens her mouth and smiles with five face shapes" width="440"><br><sub>A character moved only by the five shapes of the Lite.</sub></p>

## Three steps

1. Download `talkrig_lite-0.5.1-itch.zip` from **Releases**, don't unzip it. In Blender: **Edit > Preferences > Get Extensions**, the arrow at the top right, **Install from Disk**.
2. Select your character in Object Mode, with a calm face and open eyes. Press **N** and open the **TalkRig Lite** tab.
3. Press **Make 5 Face Shapes**, then **Show Them on My Character**.

## She blinks. Now let her talk.

Five shapes, and your character is awake. **Then the scene needs one line of dialogue, and she just stares at you.**

**TalkRig** gives her the other 62. Pick a sound file, press **Make It Speak**, hit play: the lips form your words, the lids blink, the brows lift. Sculpt one shape every evening and you're done in nine and a half weeks. Or let your character talk tonight.

<p align="center"><a href="https://rigsmith.itch.io/talkrig"><img src="images/lite-or-full.png" alt="TalkRig Lite, free: Blink left, blink right; Jaw open; Smile left, smile right. TalkRig, the full version: Speaks from your sound file; 52 ARKit shapes and 15 mouth shapes; 25 handles right on the face; iPhone face recordings; glTF and FBX for your game" width="100%"></a></p>

<p align="center"><a href="https://rigsmith.itch.io/talkrig"><img src="images/lip-sync-from-sound-file-blender.jpg" alt="A Blender character speaks from a sound file, with the TalkRig panel beside her" width="100%"></a></p>

<table><tr><td width="50%"><a href="https://rigsmith.itch.io/talkrig"><img src="images/52-arkit-shape-keys-blender.jpg" alt="One Blender character with many expressions, 52 ARKit shape keys made by TalkRig"></a></td><td width="50%"><a href="https://rigsmith.itch.io/talkrig"><img src="images/face-control-rig-blender.jpg" alt="Handles on the lips, brows and lids of a Blender character and a board of sliders"></a></td></tr></table>

**[Watch the film on YouTube and hear her speak](https://youtu.be/ZzzZOxc42a4)**

<p align="center">
<a href="https://github.com/rigsmith-tools/talkrig-lite/releases/latest"><img src="images/button-lite.png" alt="Download TalkRig Lite, free" height="50"></a>
&nbsp;
<a href="https://rigsmith.itch.io/talkrig"><img src="images/button-full.png" alt="Get TalkRig, the full version" height="50"></a>
</p>

## Limits of the Lite

- The head needs eyes of its own and lips that can open. Melted eyes, as on some AI models: the Lite tells you before it changes anything, and makes only the shapes that work there.
- Hair or a mask over the face has to be a separate object.
- Five shapes. It doesn't speak.
- Made for heads built like a person. Animals are not tested.

## Questions

### Why does the eyelid go through the eye?

A shape key moves every point in a straight line, and the eye is a ball. Halfway down, the straight line cuts through it. The lid needs an extra shape on the way. The Lite builds that in.

### How do I make the shapes by hand?

Select the head. In the Object Data tab, under **Shape Keys**, press **+** once for the Basis and once for each shape. Set the value to 1, form the face in Sculpt Mode, set it back to 0. When the jaw opens, leave the upper lip alone: on a real face it hardly moves.

### How do I animate them?

Hover over the value of a shape and press **I** to set a key. A blink is short: closed two or three frames after it starts, open again a few frames later.

### Can it lip sync a sound file or make all 52 ARKit shapes?

The full version can. It makes 52 ARKit shapes and 15 mouth shapes for speech on the same face, and moves the lips from your sound file: [TalkRig for Blender](https://rigsmith.itch.io/talkrig).

## Something doesn't work?

Open an issue with your Blender version, a picture of the head and the sentence from the panel.

Buttons with a lock belong to the full version. A click shows what it does, Esc closes the window.

The code was written with the help of AI and tested in Blender 4.5, 5.2 and 5.3 on Windows, macOS and Linux. License: GPL-3.0-or-later, the whole source is here. Credits: ICT-FaceKit (USC ICT, MIT), see `data/NOTICE.txt`.
