# Hardware: getting your turntable into Music Assistant

The provider listens to a **live audio source** in Music Assistant. It needs no hardware of its
own, but your turntable (or CD player, tape deck, ...) has to reach Music Assistant as such a
source, and the source has to **allow audio analysis** (an option in the source's own settings;
on by default for the sources below).

Music Assistant offers two kinds of live sources that can be analysed:

- **Sendspin line-in**: a Sendspin device with an audio input streams it to Music Assistant.
  Most of the options below are this kind.
- **VBAN Receiver**: audio sent over the network with the VBAN protocol, for example from a
  computer.

The provider itself runs inside Music Assistant, on whatever Music Assistant runs on; it is
developed and tested on a Home Assistant Blue (ODROID-N2+), so a small machine is enough.

## Options

### A USB turntable on an ESP32-S3 (what the developer uses)

Many turntables have a **USB output** (a built-in USB sound card). An ESP32-S3 board with USB
host support, running [ESPHome](https://esphome.io) with its
[`usb_audio`](https://esphome.io/components/microphone/usb_audio/) and
[Sendspin](https://esphome.io/components/sendspin/) components, turns that USB output into a
Sendspin line-in over Wi-Fi.

- Developed and tested with a [Freenove ESP32-S3 development board (FNK0099)](https://store.freenove.com/products/fnk0099)
  (ESP32-S3-WROOM-1 N16R8: 16 MB flash, 8 MB PSRAM; two USB-C ports: the USB-OTG one takes the turntable's USB cable)
  and a **Lenco LS-50WD V2** USB turntable.
- Any ESP32-S2, ESP32-S3 or ESP32-P4 board with USB OTG host should work; a board with PSRAM is
  recommended.
- **Input level:** many USB turntables and cheap USB audio interfaces start with a high input
  gain (+10 dB or more), which clips loud passages inside the device before ESPHome receives a
  single sample. [esphome-usb-audio-gain](https://github.com/ChrisMisker/esphome-usb-audio-gain)
  is a drop-in replacement for ESPHome's `usb_audio` that sets the device's own capture gain
  (fixed, or adjustable from Home Assistant), so the signal is not clipped in the first place.
- Give the board a good Wi-Fi signal: a weak link shows up as short dropouts in the stream (see
  [What to expect](what-to-expect.md)).

### A ready-made line-in device: Apollo CAST PRO-1

The [Apollo Automation CAST PRO-1](https://apolloautomation.com/products/cast-pro-1) is an ESP32-S3 device running
ESPHome with a **3.5 mm line input** that appears in Music Assistant as a Sendspin source. Connect
the turntable's line output (or a phono preamp's output) to it. The developer used one before
switching to the USB setup above.

- A turntable **without a built-in preamp** needs a phono preamp in between.
- Per the vendor, while the line-in streams the device itself outputs audio only optically.

### A Raspberry Pi with a sound card: sendspin-cli

[sendspin-cli](https://github.com/Sendspin/sendspin-cpp-cli#installation) turns a Raspberry Pi (or any Linux
computer, an Apple-silicon Mac or a Windows PC) into a Sendspin player, and with `--input` also into a Sendspin
**source**: it streams a sound card's input to Music Assistant. That gives you more choice than an ESP32: any USB
sound card or audio interface with a line input (or a phono input, or a USB turntable itself) that Linux supports,
and the same Pi can play music in that room too.

- **Install** on Raspberry Pi OS with the project's guided installer (it shows every command that needs root and
  asks first):
  `curl -fsSL https://raw.githubusercontent.com/Sendspin/sendspin-cpp-cli/main/scripts/get_started_linux.sh | bash`
  (or download the `.deb` from its releases). Prefer to read a script before running it: download it, read it, then
  run it, as its README shows.
- **The input:** `sendspin-cli -l` lists the sound devices; start the player with `--input hw:1,0` (your card) or
  `--input default`. It captures at 48 kHz, stereo, 16-bit where the card supports it. See the project's README for
  the config file and the systemd service.
- **Pairing:** Music Assistant has to pair with the player once; on Home Assistant OS,
  `--pairing-token-endpoint 172.30.32.1:8930` lets Music Assistant pair by itself (see the project's README).
- The same tips apply as below: line level (a phono preamp for a turntable without one) and no clipping.
- Not tested by the developer.

### A computer with a line-in: VBAN

A computer with an audio input (or a USB audio interface) can send that input to Music Assistant
with VBAN, for example with [Voicemeeter](https://vb-audio.com/Voicemeeter/) on Windows. Add the
*VBAN Receiver* provider in Music Assistant and select its source in this provider's settings.
Not tested by the developer.

### Other ESPHome devices with an audio input

Any ESPHome device that can stream an audio input as a Sendspin source should work, for example
an ESP32 with an I2S ADC board for an analog line input. Not tested by the developer; check the
[ESPHome Sendspin documentation](https://esphome.io/components/sendspin/) for what is supported.

## Tips

- **Line level, not phono level.** The input needs line level: a turntable with a built-in
  preamp, or a phono preamp in between. A phono signal straight into a line input is far too
  quiet.
- **No clipping.** A clipped signal still gets recognized, but less reliably; set the input level
  so loud passages stay below full scale.
- **Any common audio format works:** 16-, 24- or 32-bit, at 44.1, 48 or 96 kHz. On a Sendspin
  player the provider gets 32-bit audio; on other players the format the source sends.
- **One player change restarts the session.** The sample rate follows the player you listen on;
  switching players starts a new analysis session. That is normal: the track is recognized again
  within seconds.
- Tested hardware is listed above; please share setups that work (or don't) under
  [Hardware & setups](https://github.com/ChrisMisker/music-assistant-vinyl-recognizer/discussions/categories/hardware-setups)
  in the Discussions.
