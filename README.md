# Upres

Upscales and cleans up video with AI, on your own computer. Nothing is uploaded.

## Start

**Windows 10 and 11:** download `Upres-Setup-<version>.zip` from the
[newest release](https://github.com/xXBentRealityXx/Upres/releases/latest), unzip it and run the
installer. Then start Upres from the Start menu.
Windows may warn about an unknown publisher, because the installer is not signed: choose
**More info**, then **Run anyway**. The first start downloads the parts for your graphics card,
about 1.5 GB for NVIDIA. For later versions, see [Updates](#updates).

For NVIDIA cards, install driver 580 or newer first. With an older driver Upres uses DirectML
instead, which works but is slower. After updating the driver, Upres downloads the faster parts
the next time it starts.

**Linux and macOS:** install FFmpeg, then run `./start.sh`. Upres opens in your browser. Keep the
console window open while you use it.

## Use

1. Open a video, or drop one on the window. On Windows you can also right-click a video and
   choose **Open with**. In a browser, a dropped file has to be copied first, so opening is
   better for large files.
   The window starts in the **Basic** view. See [Basic and Advanced](#basic-and-advanced).
2. Say what kind of video it is, then press **Suggest settings** to measure noise, compression
   blocks, interlacing, faded color, camera shake, hum and hiss. It switches on repairs, but
   leaves stabilizing to you.
3. Choose a size, and in the Advanced view a model. **Preview frame** shows a before/after you can
   drag, zoom and pan. **Preview 3 s** plays a processed clip, which is the only way to judge flicker and motion.
   **Listen** plays 8 seconds of repaired sound, and lets you switch to the original.
4. Press **Export video**. Exports queue up and run one at a time.
   The viewer follows the export as it works, with the original beside it, and you can zoom, pan
   and move the divider while it runs. Moving the timeline or pressing **Stop watching** goes back
   to your video. **Watch** in the list of exports picks it up again.

### Basic and Advanced

Switch between the two views at the top right. Nothing you have set changes when you do.

- **Basic** asks what kind of video it is and shows the few settings that most videos need. Kinds
  are the ready-made presets and those you saved. If something is on that this view has no control
  for, it is listed under **Also in use**. From there you can show it in Advanced or reset it.
  Controls for filmed screens, turned or cropped videos and separate parts appear when you need them.
- **Advanced** has everything. Click the title of a section to fold it. A folded section shows
  what is on in it.

The rest of this page describes the Advanced view.

### Cutting, cropping and joining

The bar under the timeline shows the parts of your video.

- **Set start** and **Set end** keep one stretch. **Split** cuts at the current position, and
  **Leave out** drops the part you are on. A part that is left out is hatched, and **Put back**
  returns it. **Whole video** starts over. Only what you keep is processed.
- **Crop** lets you drag the edges of the picture. **Remove black bars** finds them for you.
  **Turn left** and **Turn right** fix sideways video.
- To join videos, open them together, tick **Join into one video** and put them in order with
  **Up** and **Down**. The first one decides the shape and frame rate. Others with a different
  shape get black bars.

Your edits are remembered for the next time you open the same video. The original file is never
changed. Subtitles and chapters are left out of an edited video, because their times no longer fit.

### Different settings per scene

Press **Find scenes** to split the video at its cuts, or use **Split**. Click a part, tick **Own
settings for this part** and change what you like, such as brightness for a dark scene. An orange
line marks parts with their own settings. Size, frame rate, sound and export settings are always
shared.

### What holds an export up

All steps work at the same time, each on a different frame, so the slowest one sets the pace. The
list of exports names it. Point at that line to see how long every step takes per frame. `upres-cli
run` prints the same at the end. If the slowest step is the AI model, the graphics card is the limit.

On NVIDIA cards, Upres can do three of the other steps on the graphics card too: noise reduction,
flicker reduction and color correction. The first frames of each export are done both ways. The card
gets a step only if the pictures match and it keeps up with the processor, and only if enough
graphics memory is free. To keep these steps on the processor, set the environment variable
`UPRES_CARD_STEPS` to `0`.

Windows Task Manager shows little of this, because its 3D graph leaves out AI work. `nvidia-smi`
in a terminal shows how busy the card really is.

### Pausing

**Pause**, in the list of exports, stops the work and frees the graphics card, for a game for
example. **Resume** carries on. Exports also survive closing Upres, a crash or a power cut: the
next time you open Upres they are in the list, paused, and lose at most the last few minutes of
work. An export that failed, because the disk was full for example, has **Try again**.

Until an export is finished, its parts are in a folder next to the result whose name ends in
`.part`. **Cancel** deletes it. At the end the parts are joined, so for a moment an export needs
twice its size on the disk. An export starts over if the video or its settings have changed.

### Many videos at once

Press **Open folder**, or drop several videos or a folder on the window. Upres lists every video
it finds, including those in subfolders, and leaves out its own earlier results. Click a video in
the list to preview it, choose the settings, then press **Export all**. Every video gets the same
settings and is saved next to its original, unless you choose another folder.

- **Suggest clean-up for each** measures every video and chooses its clean-up settings itself.
- If you set up a filmed screen, the screen is looked for in each video. Click through the list
  first to check or correct the corners.
- A video that fails is marked in the list of exports, and the rest carry on.
- **Sleep when finished**, in the list of exports, puts the PC to sleep a minute after the last
  one. It stays awake if none of them worked. This is only in the Windows program.

### Presets

**Save settings** keeps the current settings under a name, and choosing the name applies them.
Saving under the same name replaces them. The start, end and screen corners belong to one video,
so they are not saved. The ready-made presets are starting points, and keep your export format.

### Comparing models

**Compare models** runs two to four models on the frame you are looking at and shows them next to
the original. Zooming and panning moves all of them together. Each shows its speed and roughly
how long the whole video would take. **Use this model** picks one.

Keys: `P` preview, hold `B` for the original, arrows step frames, `Space` pauses a clip, `S`
splits, `Delete` leaves a part out, `Page Up` and `Page Down` go to the next part.

### Models

| Model | Use it for | Speed |
|---|---|---|
| General | Most camera footage | Fast |
| Video | Real footage where steadiness matters most | Slow |
| Detail 4x | Small or badly damaged sources | Slow |
| Detail 2x | 1080p to 4K | Slow |
| Animation | Cartoons and anime | Fast |
| Animation detail | Clean, high-quality drawings | Medium |

**Video** combines detail from the frames around each one, so it can recover detail that no
single frame holds, and its result usually shimmers less. The others look at one frame at a
time. Video is not always the best choice, so compare it with General on your own footage.

Models are downloaded the first time you use them: 51 MB for Video, 292 MB for faces, 25 MB for
new frames, and up to 64 MB for the others.

### Your own models

There are many free upscaling models made by others, for DVDs, old cartoons or film grain for
example. Press **Add a model** and choose the file, or drop it on the window. It then appears in
the list and in **Compare models**. Upres can use `.pth`, `.pt` and `.safetensors` files of the
types ESRGAN, Compact (SRVGGNet) and SPAN, and says so when a file is something else. A file
cannot run code when it is added. Check the license of a model before you publish what it made.

### TensorRT

On RTX 30-series cards and newer, Upres can also run models with NVIDIA TensorRT. The first time
you use a model, it runs a sample both ways, and keeps TensorRT only if the picture matches and it
is faster. The test runs in a separate process, so trouble there cannot stop Upres. That first start takes longer. `upres-cli bench` shows the outcome for each model, and
`upres-cli bench --retest` measures again. To never use it, set the environment variable
`UPRES_TENSORRT` to `0`.

If results look waxy, lower **Smoothing**, raise **Blend in original**, or add a little film
grain. AI models invent plausible detail. Do not rely on them to read a face or number plate.

### Color

For old tape and film, start with **Auto correct color**. It measures each shot and fixes greyed
blacks, faded reds and tints, changing gradually within a shot and starting fresh at each cut.

- **Deepen blacks** finds the darkest part of the picture and pulls it down to true black.
- **Restore reds** strengthens reds and mostly leaves skin tones alone.
- The rest are ordinary manual controls. Double-click a slider to reset it.

No program can know which colors a film is meant to have, but a good picture of it shows them. Go
to a moment that you have a good screenshot of, such as a frame of the trailer, and press **Match a
good picture**. You can also paste the picture or drop it on the window. Upres looks for it up to 4
seconds before and after, compares both place by place, and uses what it learns for the whole
video. Differences in size and black bars do not matter.

- **Match a trailer** does this with many scenes at once. Choose a trailer or clip in good quality
  that has scenes in common with your video. Upres searches the whole video for them, compares up
  to 10, and leaves out scenes that the trailer shows in other colors. Titles, black bars and the
  order of the scenes do not matter. This takes a few minutes for a long video.
- **Add another** makes the match better for other scenes. Choose two or three with different
  colors and light.
- **Strength of the match** goes back towards the colors you had if the result is too strong.
- Do this after **Restore blacks and colors**, the corners and cropping. If you change those, match again.
- Save a preset to use the match for other videos from the same camera and projector.

If a scene is meant to look dark, warm or hazy, lower Auto correct color for it. Color correction
works on standard video. For an HDR video, see [HDR](#hdr).

### Old film and tape

- **Dust and dropouts** removes specks, hairs and short white lines that are there for a single
  frame, and fills them from the frames around it. Tiny fast things, such as rain, sparks or a
  distant ball, can be taken for dust. Check a short clip, and lower it if they vanish.
- **Film scratches** removes thin upright lines that run through the whole picture.

Large stains, tears, and damage that stays in place for several frames remain. The **Old film**
preset is a starting point.

### Ghosting

**Remove ghosting** takes away trails behind moving things, and double images where one frame
shows through the next. They come from strong noise reduction in cameras and recorders, from
conversions between frame rates, and from filming a screen. Upres estimates how much of the
neighbouring frames is mixed in and subtracts it, so it shows only what was really there. For
a film recorded off a screen, it also undoes how phones blend each frame with the one before to
hide noise, and follows the exposure as the camera changes it. Video without ghosting stays as it is. **Suggest settings** switches it on when it finds some.

A film that was filmed off a screen, or converted to 30, 50 or 60 frames per second by blending,
is mixed in a fixed rhythm. Upres finds that rhythm from about a second of video and follows it
through cuts and fast action, where the picture itself tells too little. It loses hold for a moment
when frames were dropped, and when a handheld camera shakes a lot. What a phone blended is
recognized after a second or two of action, or 5 to 10 if the camera also shakes and changes its
exposure. So a 3-second preview can show more ghosting than the finished video.

It makes noise slightly stronger, so combine it with **Noise reduction** on grainy video. It
cannot undo ordinary motion blur, or a shadow that always stands beside things, as in weak
antenna reception.

### Interlaced video

Tapes, DVDs and TV recordings store every second line at a time. **Rebuild interlaced lines with
AI** fills in the others more steadily than the standard filter, and is on in the presets for them.
Exports take longer. It downloads 14 MB the first time.

### HDR

**HDR**, under **Export**, turns standard video into HDR10. Lamps, sky and reflections become
brighter than white, and the rest stays as it was. Start with **Bright highlights**. **Very
bright** suits a TV that reaches 1000 nits, and **Subtle** a projector or a dimmer screen. It cannot bring
back detail in areas that are plain white in the source.

If Windows has HDR switched on for the screen that Upres is on, previews are shown in HDR as well.
On other screens they show standard colors. On a screen without HDR the exported file can look
dull and grey, so keep a standard version as well. H.264 cannot hold HDR.

**HDR recordings**, as many phones make them, normally stay HDR. **Convert to standard color**, in
the same place, turns them into ordinary video first. That is needed for everything that corrects
color, and Upres does it by itself when you set up a filmed screen or match colors. The brightest
highlights become plain white. A trailer in HDR works too: it is always converted for comparing.

### Faces

**Restore faces** rebuilds small and blurry faces with a network trained only on faces, which
general models handle worst. It guesses, so it can subtly change how someone looks. Compare it
with the original and use the lowest setting that helps. Large, clear faces are left alone.

### Filming a projector or TV

For video filmed off a screen, press **Set up** under **Filmed off a screen**. Upres finds the
screen, and you drag any corner that is off. A magnifier helps with precision.

- The screen is flattened and fills the picture, so the room around it is gone. Its proportions
  are worked out from the angle. Choose a **Shape** if they look wrong. To cut off black bars,
  place the corners on the picture instead of the screen.
- **Follow the screen** keeps it still when the camera moves, and holds on through dark scenes.
  It replaces **Stabilize**, which would follow the camera moves in the film instead.
- **Restore blacks and colors** takes away what the room and the projector add. Blacks look grey on
  a recording because a projector never shows real black, and the light of the room comes on top.
  Cameras also misjudge the color of the screen. Upres measures both at 60 moments from all over
  the video, so that every scene gets the same correction. That works best if the video has some
  different scenes. A bright scene also lights up the room, and with it the screen. So more is taken
  away from bright frames than from dark ones, by a rule measured from the same moments. For what
  is left, use **Match a good picture** or **Match a trailer** under **Color**.
- **Room light to remove** adjusts that by eye. Choose more if blacks still look grey, and less if
  dark areas lose detail.
- **Edges** makes the edges brighter if the middle of the picture is brighter than the rest, as
  most projectors do.
- **Reduce flicker and bands** evens out light that changes quickly. Bands that stand still or
  crawl slowly stay, because they cannot be told apart from the picture.
- **Reduce room echo**, under **Sound**, makes voices sound closer. Leave it off for sound
  without echo, which it can only make worse.

Set this up before **Suggest settings**, so that the dark room is not measured. A fine pattern
of lines (moiré) between the camera and the screen cannot be removed.

### Motion

- **Stabilize** measures the camera's path, smooths it and moves each frame onto it. It crops
  the edges by up to a fifth, less at low settings. Deliberate pans are kept.
- **Frame rate** draws new frames between the real ones. Film at 24 fps loses its cinematic
  look when smoothed, so try a clip first.
- **Speed** makes slow motion the same way. Sound is stretched to match without changing pitch.
  Subtitles and chapters are left out.

New frames are never invented across a cut. Fast motion behind thin objects can still smear.

### Sound

- **Reduce hiss and noise** learns the background noise from the quietest moments and turns it
  down. Too much can make voices sound hollow.
- **Remove mains hum** finds 50 or 60 Hz hum and its overtones, and does nothing if there is none.
- **Reduce room echo** is for sound recorded from across a room.
- **Even out volume** raises quiet passages.

**Use a better sound recording** is for a filmed film or concert, for example. It takes the sound from
another file: a video or a sound file with a cleaner recording of the same thing. Upres listens to
both, finds where they match and puts the good one in its place, also if your recording starts in
the middle, was paused, or runs slightly faster or slower. Where the other file has nothing that
fits, your own sound stays. If the two do not belong together, it says so and changes nothing.
Files with several languages are tried one by one. Repairs are switched off, as they are meant
for the old sound. The new sound has at most two channels. Check it with **Listen**.

Sound you do not repair is copied without re-encoding when the format allows it.

### Updates

In the Windows program, press the version number at the top, then **Choose a downloaded update**
and pick the new installer or the zip it came in. Upres closes, installs it and starts again.
Unfinished exports pause and can carry on afterwards.

To get new versions without downloading them yourself, enter `github.com/xXBentRealityXx/Upres`
there. Upres then looks for a new version once a day and shows a button. It contacts GitHub only if a page is set,
and refuses a file that does not match the checksum GitHub gives for it.

## Command line

On Windows, open PowerShell and go to the folder first. On Linux and macOS, use `./start.sh` in
place of `.\upres-cli`.

```
cd $env:LOCALAPPDATA\Programs\Upres
.\upres-cli bench                                          speed of each model on this PC
.\upres-cli info                                           devices, encoders and models
.\upres-cli bench --size 720x480 --only general video     the same for a DVD-size source
.\upres-cli run old.avi --auto --size 1080p                measure, clean and upscale
.\upres-cli run ep1.mkv ep2.mkv -o D:\out --model animation --size 2160p
.\upres-cli run "D:\Home videos" --preset "Phone video"     every video in a folder
.\upres-cli run noisy.mp4 --model none --size 1x --denoise 0.6      clean only, no AI
.\upres-cli run tape.avi --blacks 0.8 --reds 0.6 --size 1080p         fix faded color
.\upres-cli run film.mp4 --corners auto --screen-color 1 --banding 0.6 --ghosting --echo 0.3 --auto     filmed off a screen
.\upres-cli run film.mp4 --match frame.png@1:23        colors from a good picture of that moment
.\upres-cli run film.mp4 --match-trailer trailer.mp4     colors from all scenes they share
.\upres-cli run film.mp4 --sound film.m4a                 a better recording of the same sound
.\upres-cli run phone.mov --hdr standard --auto-color 0.6 an HDR recording in standard color
.\upres-cli bench --only reading                          processor or graphics card for reading 4K
.\upres-cli run reel.mov --dust 0.6 --scratches 0.5 --size 1080p      old film
.\upres-cli run camera.mp4 --ghosting --size 1080p         trails and double images
.\upres-cli run film.mkv --keep 0:10-1:25 --keep 3:00-4:10 --crop auto
.\upres-cli run a.mp4 b.mp4 --join -o trip.mp4             one video from several
.\upres-cli run holiday.mp4 --size 2160p --hdr 600         standard video to HDR
.\upres-cli run home.avi --model video --faces 0.5 --stabilize 0.5 --fps 50 --hum --hiss 0.5
.\upres-cli run --help                                     all options
```

`Ctrl+C` stops an export. Run the same command again to carry on.

## How it works

FFmpeg decodes, deinterlaces and removes compression blocks. Ghosting is unmixed. Dust and scratches are found and
filled. A motion-compensated filter
averages out noise across up to seven frames. Color is corrected at 16-bit precision. The network upscales
the frames and faces are rebuilt. A second motion-compensated pass steadies the texture. Then
the picture is stabilized and new frames are drawn: their motion is measured at the source's
size but applied to the finished frames. FFmpeg then encodes the result with the original
audio, subtitles and chapters. The stages run in parallel. The video is written in parts of two
minutes, which are joined at the end without encoding them again.

- `models.py`, `networks.py`: read the PyTorch weights and write ONNX, so PyTorch is not needed
- `video_model.py`: runs the multi-frame model over videos of any length
- `motion.py`, `stabilize.py`, `faces.py`, `audio.py`: the features of those names
- `screen.py`: finds, flattens and follows a filmed screen, and evens out flicker
- `match.py`: matches the colors to a good picture
- `trailer.py`: finds the scenes that a trailer shares with a video
- `soundtrack.py`: finds and swaps in a better recording of the sound
- `smear.py`: undoes how phones blend each frame with the one before
- `screenlight.py`: gives a filmed screen its blacks and colors back
- `rhythm.py`: finds out how a film was mixed when it was filmed or converted
- `engine.py`: device selection, tiling, recovery when video memory runs out
- `faster.py`: tests whether TensorRT beats CUDA on this graphics card
- `batch.py`, `presets.py`: videos opened together, and saved settings
- `own_models.py`: recognizes and checks models that you add
- `unfinished.py`: keeps what an unfinished export needs to carry on
- `temporal.py`: noise and flicker reduction
- `ghosting.py`: trails and double images
- `deinterlace.py`: the missing lines of interlaced video
- `edit.py`: parts, scenes, black bars and joining
- `updates.py`: checks and prepares new versions
- `film.py`: dust, dropouts and scratches
- `hdr.py`: standard video to HDR10, and HDR to standard
- `color.py`: color correction
- `pipeline.py`: settings, threading, previews
- `ffmpeg.py`, `analyze.py`: decoding, encoding, detecting defects
- `server.py`, `static/`: the app
- `windows/upres.cpp`: the Windows program. It shows the app in its own window with WebView2,
  which is part of Windows, and runs the rest as a hidden process through `desktop.py`
- `components.py`: downloads the AI runtime and FFmpeg for the Windows program
- `windows/build.py`: builds the installer, on Linux

Tests: `pip install pytest`, then `python -m pytest`.

## Limits

- HDR10 color is kept, but HDR10 mastering metadata and Dolby Vision layers are not.
- Video with a variable frame rate becomes constant frame rate.
- Color correction and face restoration are for standard video. Convert HDR first.
- Stabilizing cannot undo blur from camera shake, or the wobble of rolling shutter.

## Credits

| Part | Source | License |
|---|---|---|
| Real-ESRGAN models | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD 3-Clause |
| Video model | [RealBasicVSR](https://github.com/ckkelvinchan/RealBasicVSR) | Apache 2.0 |
| Interlaced lines | NNEDI3 by tritical, weights from [znedi3](https://github.com/sekrit-twc/znedi3), downloaded when needed | GPL 2 or later |
| New frames | [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 4.26 | MIT |
| Face restoration | [RestoreFormer](https://github.com/wzhouxiff/RestoreFormer) | Apache 2.0 |
| Face detection | [libfacedetection](https://github.com/ShiqiYu/libfacedetection.train) | BSD 3-Clause |
