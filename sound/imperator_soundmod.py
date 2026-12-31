r"""Add sound effects to an Imperator: Rome mod.

HOW TO USE IT  (Windows, with Imperator: Rome installed)

  1. Install Python, 64-bit, 3.10 or newer: https://www.python.org/downloads/
     Once only. There is nothing else to install.

  2. Put this file in your mod's "sound" folder, together with your sound files
     (wav, mp3, flac, ogg or aiff). Make the "sound" folder if your mod has none.

         Documents\Paradox Interactive\Imperator\mod\my_mod\
             descriptor.mod
             sound\
                 imperator_soundmod.py      <- this file
                 click.wav                  <- your sounds
                 on_battle_won.mp3
                 war_horn.wav

  3. Name each sound file for what it should do (see NAMING YOUR FILES).

  4. Double-click this file. A window says what each sound file became.
     If a text editor opens instead: click the folder's address bar, type  cmd  and press
     Enter, then type  python imperator_soundmod.py  and press Enter.
     (If  python  is not found, type  py  instead of  python.)

  5. Start the game with your mod enabled and listen.

  To change or add sounds: edit the files, double-click again, restart the game.


NAMING YOUR FILES

  To REPLACE a game sound, give your file that sound's name, for example:
      click, confirm, close, mouse_over     interface sounds
      province_select                       selecting a province
      unit_select_army                      selecting an army
      diplomacy_war_declare_war             declaring war
      mx_mood_war_01                        a war music track
  For EVERY name: run the script, type  names  in its window and press Enter.
  (Music shorter than the track it replaces is followed by silence.)

  To play a sound when something happens to the player, with no scripting, use:
      on_battle_won      on_battle_lost      on_great_battle_won   on_great_battle_lost
      on_war_ended       on_ruler_change     on_invention          on_legion_raised
      on_great_work_completed

  ANY OTHER NAME makes a new sound that you play yourself. For war_horn.wav in my_mod:
      in events, decisions, ...     play_sound_effect = "event:/MOD/my_mod/war_horn"
      on a button in a .gui file    clicksound = "event:/MOD/my_mod/war_horn"
  The window shows the exact line for each file, and saves it in _sounds.txt.


WHAT IT ADDS TO YOUR MOD

      sound\00_my_mod.audio2
      sound\my_mod_banks\
      common\on_action\my_mod_sounds.txt     (only for the on_ names)

  Upload those with your mod. Players need nothing installed. This file, your sound
  files and _sounds.txt can be left out of the upload. To remove your sounds, delete
  the three items above. The on_ names change the game's checksum; other sounds do not.


OPTIONAL, FROM A TERMINAL

  Sounds kept in another folder, 6 dB quieter:
      python imperator_soundmod.py make "C:\my sounds" --mod "C:\...\mod\my_mod" --volume -6

  Keep a game sound's own volume and pitch variation, or play one of several files at
  random. Find the full name, list it in a text file, then build (use this or the
  double-click for a mod, not both):
      python imperator_soundmod.py list generic_click
      python imperator_soundmod.py build sounds.txt --mod "C:\...\mod\my_mod"
  where sounds.txt has lines like
      event:/SFX/UI/Generic/sfx_ui_generic_click = first.wav, second.wav
"""

from __future__ import annotations

import argparse
import array
import ctypes as C
import functools
import math
import os
import re
import struct
import sys
import traceback
import uuid
from collections.abc import Container, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

# The part of the header above that lists the file names.
NAMES_HELP = __doc__.split("\n\n\n")[1]

DEFAULT_GAME = Path(r"C:\Program Files (x86)\Steam\steamapps\common\ImperatorRome")
FMOD_VERSION = 0x00020105  # the FMOD the game ships
AUDIO_SUFFIXES = (".wav", ".ogg", ".mp3", ".flac", ".aif", ".aiff")

# File names that play a new sound at a moment in the game: name -> on_action (country scope).
MOMENTS = {
    "on_battle_won": "on_battle_won_country",
    "on_battle_lost": "on_battle_lost_country",
    "on_great_battle_won": "on_great_battle_won_country",
    "on_great_battle_lost": "on_great_battle_lost_country",
    "on_war_ended": "on_ending_war",
    "on_ruler_change": "on_ruler_change",
    "on_invention": "on_invention",
    "on_legion_raised": "on_legion_raised",
    "on_great_work_completed": "on_great_work_completed",
}
# First line of the on_action file written here; a file without it is someone else's.
HOOKS_HEADER = "# Written by imperator_soundmod.py."

# Every GUID written here is derived from this, so the same input gives the same files.
NAMESPACE = uuid.UUID("8d1c8a52-6f0b-4c53-9a53-3a9d4c0f7b1e")

# A "clean" event plays a file as it is. It is a copy of this vanilla event, which has one
# instrument and nothing else, routed to CLEAN_BUS.
CLEAN_TEMPLATE = "event:/SFX/UI/Diplomacy/sfx_ui_diplomacy_fabricate_claim"
# Stereo and on the player's effects volume slider. (bus:/MOD folds stereo to mono; bus:/
# ignores the slider.)
CLEAN_BUS = "bus:/SFX/Events"
# The fixed equalisers after that bus (SFX bus, then master), read from the game's mixer as
# (Hz, Q, dB). Their inverses are applied to the audio beforehand.
CLEAN_EQ = ((48.7475, 0.707, 2.069), (5963.974, 0.707, 1.5517), (649.7227, 0.707, 1.5517),
            (165.5185, 0.707, -2.069), (3859.877, 0.707, 0.5172))
# Cancels the bus fader (-2.8 dB) and the master limiter's boost (about +9 dB), so quiet and
# moderate material comes out at the level of the file.
CLEAN_GAIN_DB = -6.2

# Mixing borrowed, in a sound list, for a vanilla event that ships with no audio at all.
DEFAULT_TEMPLATE = "event:/SFX/UI/Generic/sfx_ui_generic_click"


class SoundModError(Exception):
    """A problem to tell the user about, in words; no traceback needed."""


@dataclass(frozen=True)
class Sample:
    """Decoded audio: interleaved 16-bit frames."""
    channels: int
    rate: int
    pcm: bytes

    @property
    def frames(self) -> int:
        return len(self.pcm) // (2 * self.channels)

    @property
    def frames_48k(self) -> int:
        """Its length in the unit of a bank's timelines."""
        return self.frames * 48000 // self.rate


@dataclass(frozen=True)
class GameEvent:
    guid: bytes
    banks: list[Path]  # the vanilla banks that define it


@dataclass
class Override:
    """An event to publish from a cut-down copy of a vanilla bank, with the user's audio."""
    guid: bytes  # the vanilla event that is copied
    publish_as: bytes  # the same GUID replaces it; another one adds a new event
    name: str
    files: list[Path] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)


@dataclass(frozen=True)
class ListEntry:
    """One line of a sound list: `name [like template] = files`."""
    name: str
    like: str | None
    files: list[Path]


@dataclass
class Sound:
    """One file of a sound folder, and what its name says it is for."""
    file: Path
    name: str
    event: str
    replaces: bool = False
    moment: str | None = None  # the on_action that plays it
    unused_by_game: bool = False  # named like a vanilla event that nothing ever plays
    game_mixing: bool = False  # kept inside the vanilla event rather than made clean


# --- finding the game --------------------------------------------------------------------


def game_root(path: Path) -> Path | None:
    """The install folder that `path` is, or is inside."""
    return next((p for p in (path, *path.parents)
                 if (p / "binaries" / "fmodstudio.dll").is_file() and (p / "game" / "sound").is_dir()), None)


def steam_libraries() -> list[Path]:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            steam = Path(winreg.QueryValueEx(key, "SteamPath")[0])
        text = (steam / "steamapps" / "libraryfolders.vdf").read_text(encoding="utf-8", errors="replace")
    except (ImportError, OSError):
        return []
    return [steam, *(Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', text))]


def find_game() -> Path | None:
    guesses = [os.environ.get("IRSE_GAME_DIR"), DEFAULT_GAME,
               *(library / "steamapps" / "common" / "ImperatorRome" for library in steam_libraries())]
    return next((root for guess in guesses if guess and (root := game_root(Path(guess)))), None)


# --- FMOD, from the game's own DLLs ------------------------------------------------------


class Fmod:
    """A silent FMOD system, used to read the game's banks and to decode audio files."""

    def __init__(self, game: Path):
        binaries = game / "binaries"
        if not (binaries / "fmodstudio.dll").is_file():
            raise SoundModError(f"no Imperator install at {game} (use --game)")
        self.banks_dir = game / "game" / "sound" / "banks"
        self.bank_paths = [*sorted(self.banks_dir.glob("*.bank")),
                           *sorted((game / "game" / "dlc").glob("*/sound/banks/*.bank"))]
        os.add_dll_directory(str(binaries))
        self._core_dll = C.WinDLL(str(binaries / "fmod.dll"))
        self._studio_dll = C.WinDLL(str(binaries / "fmodstudio.dll"))
        self._system, self._core = C.c_void_p(), C.c_void_p()
        studio = self._studio_dll
        self._check(studio.FMOD_Studio_System_Create(C.byref(self._system), FMOD_VERSION), "create")
        self._check(studio.FMOD_Studio_System_GetCoreSystem(self._system, C.byref(self._core)), "core system")
        self._check(self._core_dll.FMOD_System_SetOutput(self._core, 4), "silent output")  # NOSOUND_NRT
        self._check(studio.FMOD_Studio_System_Initialize(self._system, 32, 4, 0, None), "initialise")

    @staticmethod
    def _check(result: int, what: str) -> None:
        if result:
            raise SoundModError(f"FMOD {what} failed (FMOD_RESULT {result})")

    @functools.cached_property
    def events(self) -> dict[str, GameEvent]:
        """Every vanilla event by path. Loads the game's banks on first use."""
        # All banks first: an event only has a path once the strings bank is loaded.
        banks = [(path, self._load_bank(path)) for path in self.bank_paths]
        events: dict[str, GameEvent] = {}
        for bank_path, bank in banks:
            for description in self._event_descriptions(bank):
                buffer = C.create_string_buffer(512)
                if self._studio_dll.FMOD_Studio_EventDescription_GetPath(description, buffer, len(buffer), None):
                    continue
                name = buffer.value.decode()
                if not name.startswith("event:"):
                    continue
                guid = (C.c_ubyte * 16)()
                self._studio_dll.FMOD_Studio_EventDescription_GetID(description, guid)
                events.setdefault(name, GameEvent(bytes(guid), [])).banks.append(bank_path)
        return events

    def _load_bank(self, path: Path) -> C.c_void_p:
        bank = C.c_void_p()
        self._check(self._studio_dll.FMOD_Studio_System_LoadBankFile(self._system, str(path).encode(), 0,
                                                                     C.byref(bank)), f"load {path.name}")
        return bank

    def _event_descriptions(self, bank: C.c_void_p) -> list[C.c_void_p]:
        count, got = C.c_int(), C.c_int()
        self._studio_dll.FMOD_Studio_Bank_GetEventCount(bank, C.byref(count))
        if not count.value:
            return []
        handles = (C.c_void_p * count.value)()
        self._studio_dll.FMOD_Studio_Bank_GetEventList(bank, handles, count.value, C.byref(got))
        return [C.c_void_p(handle) for handle in handles[: got.value]]

    def bus_guid(self, path: str) -> bytes:
        _ = self.events  # buses exist once the banks are loaded
        bus, guid = C.c_void_p(), (C.c_ubyte * 16)()
        self._check(self._studio_dll.FMOD_Studio_System_GetBus(self._system, path.encode(), C.byref(bus)),
                    f"find {path}")
        self._check(self._studio_dll.FMOD_Studio_Bus_GetID(bus, guid), "bus id")
        return bytes(guid)

    def is_simple(self, guid: bytes) -> bool:
        """2D, plays once, and takes no parameters from the game: safe to swap for a clean event."""
        _ = self.events  # loads the banks
        description, is_3d, one_shot, parameters = C.c_void_p(), C.c_int(), C.c_int(), C.c_int()
        studio = self._studio_dll
        self._check(studio.FMOD_Studio_System_GetEventByID(self._system, (C.c_ubyte * 16)(*guid),
                                                           C.byref(description)), "find event")
        studio.FMOD_Studio_EventDescription_Is3D(description, C.byref(is_3d))
        studio.FMOD_Studio_EventDescription_IsOneshot(description, C.byref(one_shot))
        studio.FMOD_Studio_EventDescription_GetParameterDescriptionCount(description, C.byref(parameters))
        return not is_3d.value and bool(one_shot.value) and not parameters.value

    def decode(self, path: Path) -> Sample:
        """Any format FMOD reads (wav, ogg, mp3, flac...)."""
        if not path.is_file():
            raise SoundModError(f"audio file not found: {path}")
        core = self._core_dll
        sound = C.c_void_p()
        mode = 0x00000100 | 0x00002000 | 0x00004000  # CREATESAMPLE | OPENONLY | ACCURATETIME
        self._check(core.FMOD_System_CreateSound(self._core, str(path.resolve()).encode("utf-8"), mode, None,
                                                 C.byref(sound)), f"open {path.name}")
        try:
            sample_format, channels, bits = C.c_int(), C.c_int(), C.c_int()
            rate, priority, length, read = C.c_float(), C.c_int(), C.c_uint(), C.c_uint()
            self._check(core.FMOD_Sound_GetFormat(sound, None, C.byref(sample_format), C.byref(channels),
                                                  C.byref(bits)), "format")
            self._check(core.FMOD_Sound_GetDefaults(sound, C.byref(rate), C.byref(priority)), "rate")
            self._check(core.FMOD_Sound_GetLength(sound, C.byref(length), 4), "length")  # in PCM bytes
            buffer = C.create_string_buffer(length.value)
            result = core.FMOD_Sound_ReadData(sound, buffer, length.value, C.byref(read))
            if result != 16:  # end of file is fine
                self._check(result, f"decode {path.name}")
            data = buffer.raw[: read.value]
        finally:
            core.FMOD_Sound_Release(sound)
        if channels.value not in (1, 2):
            raise SoundModError(f"{path.name}: only mono and stereo are supported")
        return Sample(channels.value, int(rate.value), to_pcm16(data, sample_format.value, path.name))


# --- audio processing --------------------------------------------------------------------


def clamp16(value: float) -> int:
    return max(-32768, min(32767, round(value)))


def to_pcm16(data: bytes, sample_format: int, name: str) -> bytes:
    """sample_format is FMOD_SOUND_FORMAT: 1 pcm8, 2 pcm16, 3 pcm24, 4 pcm32, 5 float."""
    if sample_format == 2:
        return data
    if sample_format == 1:
        return b"".join(bytes((0, value)) for value in data)
    if sample_format in (3, 4):  # keep the top two bytes of each 3 or 4 byte value
        width = sample_format
        return b"".join(data[i + width - 2: i + width] for i in range(0, len(data) - width + 1, width))
    if sample_format == 5:
        values = struct.unpack(f"<{len(data) // 4}f", data[: len(data) // 4 * 4])
        return struct.pack(f"<{len(values)}h", *(clamp16(value * 32767) for value in values))
    raise SoundModError(f"{name}: unsupported sample format {sample_format}")


def peaking(values: Iterable[float], rate: int, freq: float, q: float, gain_db: float) -> list[float]:
    """The standard (RBJ) peaking equaliser; the same band with -gain_db undoes it exactly."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / rate
    alpha, cos = math.sin(w) / (2 * q), math.cos(w)
    a0 = 1 + alpha / a
    b0, b1, b2 = (1 + alpha * a) / a0, -2 * cos / a0, (1 - alpha * a) / a0
    a1, a2 = -2 * cos / a0, (1 - alpha / a) / a0
    out, x1, x2, y1, y2 = [], 0.0, 0.0, 0.0, 0.0
    for x in values:
        y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, x, y1, y
        out.append(y)
    return out


def compensate(sample: Sample, volume_db: float = 0.0) -> Sample:
    """Undo in advance what the game's mixer will do. Always returns stereo: a mono file is
    put on both speakers at its own level."""
    source = array.array("h", sample.pcm)
    gain = 10 ** ((CLEAN_GAIN_DB + volume_db) / 20)
    out = array.array("h", bytes(4 * sample.frames))
    for channel in range(sample.channels):
        values = [v * gain for v in source[channel::sample.channels]]
        for freq, q, gain_db in CLEAN_EQ:
            if freq < sample.rate / 2:
                values = peaking(values, sample.rate, freq, q, -gain_db)
        done = array.array("h", map(clamp16, values))
        out[channel::2] = done
        if sample.channels == 1:
            out[1::2] = done
    return Sample(2, sample.rate, out.tobytes())


# --- the FMOD bank format ----------------------------------------------------------------
#
# A bank is a RIFF tree. Objects (events, timelines, instruments, waveforms, buses) sit in
# lists, start with their GUID and refer to each other by GUID. The audio is one FSB5 block
# in the final "SND " chunk. See docs/re/audio-sound-mods.md in the repository.


class Chunk:
    """A RIFF chunk: either `data`, or a `form` and `children`."""

    def __init__(self, cid: bytes, data: bytes = b"", form: bytes | None = None,
                 children: list[Chunk] | None = None):
        self.cid, self.data, self.form, self.children = cid, data, form, children

    def find(self, cid: bytes) -> Chunk | None:
        """The first chunk of this kind anywhere below."""
        for child in self.children or []:
            found = child if child.cid == cid else child.find(cid)
            if found:
                return found
        return None

    def lists(self) -> Iterator[Chunk]:
        """Every chunk below that has children, depth first."""
        for child in self.children or []:
            if child.children is not None:
                yield child
                yield from child.lists()

    def pack(self) -> bytes:
        body = self.data if self.children is None else self.form + b"".join(c.pack() for c in self.children)
        return self.cid + struct.pack("<I", len(body)) + body + b"\0" * (len(body) & 1)


def parse_chunks(data: bytes, offset: int, end: int) -> list[Chunk]:
    chunks = []
    while offset + 8 <= end:
        cid = data[offset: offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        if cid in (b"RIFF", b"LIST"):
            chunks.append(Chunk(cid, form=data[offset + 8: offset + 12],
                                children=parse_chunks(data, offset + 12, offset + 8 + size)))
        else:
            chunks.append(Chunk(cid, data[offset + 8: offset + 8 + size]))
        offset += 8 + size + (size & 1)
    return chunks


def parse_bank(data: bytes) -> Chunk:
    root = parse_chunks(data, 0, len(data))[0]
    if root.cid != b"RIFF" or root.form != b"FEV ":
        raise SoundModError("not an FMOD bank")
    return root


def new_guid(*parts: object) -> bytes:
    return uuid.uuid5(NAMESPACE, "|".join(map(str, parts))).bytes


def entry_guid(entry: Chunk) -> bytes:
    """The GUID of an object, which opens its data or its first child's."""
    return (entry.data if entry.children is None else entry.children[0].data)[:16]


def swap_guids(data: bytes, renames: dict[bytes, bytes]) -> bytes:
    for old, new in renames.items():
        data = data.replace(old, new)
    return data


def set_bank_guid(root: Chunk, guid: bytes) -> None:
    info = root.find(b"BNKI")
    info.data = guid + info.data[16:]


def set_waveform_sample(waveform: Chunk, index: int) -> None:
    """Point a "WAV " chunk at sample `index` of the bank's first FSB5 block."""
    waveform.data = waveform.data[:18] + struct.pack("<II", 0, index) + waveform.data[26:]


def set_volume(bus: Chunk, db: float) -> None:
    fader = bus.find(b"BUS ")
    fader.data = fader.data[:11] + struct.pack("<f", db) + fader.data[15:]


def set_count(listing: Chunk, items: list[Chunk]) -> None:
    """Give a list new items, with the leading count that FMOD expects."""
    listing.children = [Chunk(b"LCNT", struct.pack("<I", len(items))), *items] if items else []


def index_objects(root: Chunk) -> dict[bytes, tuple[bytes, Chunk]]:
    """GUID -> (form of the list holding it, the object) for every object in a bank."""
    objects = {}
    for listing in root.lists():
        for child in listing.children:
            if child.children or child.cid == b"WAV ":
                objects[entry_guid(child)] = (listing.form, child)
    return objects


def mentioned(chunk: Chunk, known: Container[bytes]) -> list[bytes]:
    """The GUIDs of `known` found anywhere in a chunk, in order of first appearance."""
    blob = chunk.pack()
    windows = (blob[i: i + 16] for i in range(len(blob) - 15))
    return list(dict.fromkeys(guid for guid in windows if guid in known))


def closure(wanted: Iterable[bytes], objects: dict[bytes, Chunk]) -> set[bytes]:
    """`wanted` and every object they refer to, directly or indirectly."""
    found = set(wanted)
    todo = list(found)
    while todo:
        for guid in mentioned(objects[todo.pop()], objects):
            if guid not in found:
                found.add(guid)
                todo.append(guid)
    return found


def build_fsb5(samples: list[Sample], seed: bytes) -> bytes:
    """An FSB5 block of uncompressed 16-bit samples."""
    rates = {8000: 1, 11000: 2, 11025: 3, 16000: 4, 22050: 5, 24000: 6, 32000: 7, 44100: 8,
             48000: 9, 96000: 10}
    headers, data = b"", b""
    for sample in samples:
        # A rate outside the table is written as an extra "frequency" field after the header.
        extra = b"" if sample.rate in rates else struct.pack("<II", (4 << 1) | (2 << 25), sample.rate)
        head = (bool(extra) | (rates.get(sample.rate, 9) << 1) | ((sample.channels - 1) << 5)
                | ((len(data) >> 5) << 7) | (sample.frames << 34))
        headers += struct.pack("<Q", head) + extra
        data += sample.pcm + b"\0" * (-len(sample.pcm) % 32)
    header = b"FSB5" + struct.pack("<IIIIIII", 1, len(samples), len(headers), 0, len(data), 2, 0)
    return header + bytes(12) + seed + headers + data


def attach_samples(body: bytes, fsb: bytes) -> bytes:
    """Append the sample block to a packed bank that has none, and point its header at it."""
    padding = -(len(body) + 8) % 32  # the block starts on a 32 byte boundary
    bank = bytearray(body + Chunk(b"SND ", bytes(padding) + fsb).pack())
    sndh = bank.find(b"SNDH")
    struct.pack_into("<I", bank, sndh + 4, 12)
    bank[sndh + 8: sndh + 20] = struct.pack("<HHII", 3, 8, len(bank) - len(fsb) - (len(fsb) & 1), len(fsb))
    struct.pack_into("<I", bank, 4, len(bank) - 8)
    return bytes(bank)


def hash_rows(chunk: Chunk) -> list[bytes]:
    """The 20 byte (GUID, hash) rows of the HASH chunk; none if it is laid out otherwise."""
    if len(chunk.data) < 4:
        return []
    packed, size = struct.unpack_from("<HH", chunk.data)
    if not packed & 1 or size != 20:
        return []
    return [chunk.data[4 + i * size: 4 + (i + 1) * size] for i in range(packed >> 1)]


def set_hash_rows(chunk: Chunk, rows: list[bytes]) -> None:
    chunk.data = struct.pack("<HH", len(rows) * 2 + 1, 20) + b"".join(rows)


def set_instrument_lengths(root: Chunk, wave_frames: dict[bytes, int]) -> None:
    """Timelines store how long each instrument on them plays, in 48 kHz frames: make those
    fit the new audio. Loops and long beds keep their length when the audio is shorter."""
    loop_frames = 10 * 48000
    lengths: dict[bytes, int] = {}  # instrument GUID -> frames
    multi_instruments = []
    for listing in root.lists():
        for entry in listing.children:
            if entry.form == b"WAIT":  # plays waveforms
                blob = entry.pack()
                played = [frames for wave, frames in wave_frames.items() if wave in blob]
                if played:
                    lengths[entry_guid(entry)] = max(played)
            elif entry.form == b"MUIT":  # plays other instruments
                multi_instruments.append(entry)
    for entry in multi_instruments:
        blob = entry.pack()
        played = [frames for guid, frames in lengths.items() if guid in blob]
        if played:
            lengths[entry_guid(entry)] = max(played)
    for listing in root.lists():
        for chunk in listing.children:
            if chunk.cid != b"TLNB":
                continue
            data = bytearray(chunk.data)
            for guid, frames in lengths.items():
                offset = data.find(guid, 16)
                if offset >= 0 and offset + 24 <= len(data):
                    old = struct.unpack_from("<I", data, offset + 20)[0]
                    if frames > old or old <= loop_frames:
                        struct.pack_into("<I", data, offset + 20, frames)
            chunk.data = bytes(data)


# --- replacing audio in a copy of a vanilla bank -----------------------------------------

# Lists holding one object per event, cut down to what the chosen events use: list -> object.
PER_EVENT_LISTS = {b"EVTS": b"EVNT", b"TLNS": b"TMLN", b"WAIS": b"WAIT", b"MUIS": b"MUIT",
                   b"EVIS": b"EVIT", b"PMLS": b"PMLO", b"SPIS": b"SPIT"}


def event_closure(root: Chunk, wanted: list[bytes]) -> tuple[set[bytes], dict[bytes, Chunk]]:
    """(GUIDs of every object the events use, all the per-event objects of the bank)."""
    objects = {guid: chunk for guid, (form, chunk) in index_objects(root).items()
               if (form == b"WAVS" and chunk.cid == b"WAV ") or (chunk.form and PER_EVENT_LISTS.get(form) == chunk.form)}
    if any(guid not in objects for guid in wanted):
        raise SoundModError("event is not defined in this bank")
    return closure(wanted, objects), objects


def has_audio(bank: bytes, guid: bytes) -> bool:
    keep, objects = event_closure(parse_bank(bank), [guid])
    return any(objects[g].cid == b"WAV " for g in keep)


def timeline_instruments(timeline: Chunk) -> list[bytes]:
    """The GUID of everything placed on a timeline."""
    data = next(c.data for c in timeline.children if c.cid == b"TLNB")
    if len(data) < 20:
        return []
    packed, size = struct.unpack_from("<HH", data, 16)
    if not packed & 1 or size != 24:
        return []
    return [data[20 + i * size: 36 + i * size] for i in range(packed >> 1)]


def waveforms_of(event: bytes, objects: dict[bytes, Chunk]) -> list[bytes]:
    """Every waveform an event can play, in the order its instruments reach them."""
    seen, queue, waves = {event}, [event], []
    for guid in queue:  # grows while it is walked
        chunk = objects[guid]
        if chunk.cid == b"WAV ":
            waves.append(guid)
            continue
        for child in mentioned(chunk, objects):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return waves


def layer_count(event: bytes, objects: dict[bytes, Chunk], seen: frozenset[bytes] = frozenset()) -> int:
    """How many things the event's timeline plays, nested events counted through."""
    seen = seen | {event}
    count = 0
    for timeline in (objects[g] for g in mentioned(objects[event], objects) if objects[g].form == b"TMLN"):
        for instrument in (objects[g] for g in timeline_instruments(timeline) if g in objects):
            nested = [g for g in mentioned(instrument, objects) if objects[g].form == b"EVNT" and g not in seen]
            if instrument.form == b"EVIT" and nested:
                count += layer_count(nested[0], objects, seen)
            else:
                count += 1
    return count


def assign_samples(events: list[Override], objects: dict[bytes, Chunk]) -> tuple[list[Sample], dict[bytes, int]]:
    """(the samples to store, which of them each waveform of the events plays)."""
    samples: list[Sample] = []
    wave_sample: dict[bytes, int] = {}
    for event in events:
        waves = waveforms_of(event.guid, objects)
        if not waves:
            raise SoundModError(f"{event.name}: found no audio to replace")
        used = min(len(event.samples), len(waves))
        if len(event.samples) > used:
            print(f"  note: {event.name} holds {len(waves)} audio file(s); extra files are unused")
        layers = layer_count(event.guid, objects)
        if layers > 1:
            print(f"  note: {event.name} layers or sequences {layers} sounds, so your audio can play "
                  f"more than once. To play it once: {event.name} like {DEFAULT_TEMPLATE} = file")
        base = len(samples)
        samples += event.samples[:used]
        for index, wave in enumerate(waves):
            wave_sample.setdefault(wave, base + index % used)
    return samples, wave_sample


def build_event_bank(source: bytes, events: list[Override], slug: str, label: str) -> bytes:
    """Cut the vanilla bank `source` down to `events` and give them the user's audio, so they
    keep the mixing, timing and behaviour the game gave them."""
    root = parse_bank(source)
    wanted = [event.guid for event in events]
    keep, objects = event_closure(root, wanted)
    samples, wave_sample = assign_samples(events, objects)
    for guid in keep:  # waveforms that are kept but never reached still need a valid sample
        if objects[guid].cid == b"WAV ":
            wave_sample.setdefault(guid, 0)

    for listing in root.lists():
        if listing.form in PER_EVENT_LISTS:
            set_count(listing, [c for c in listing.children if c.children is not None and entry_guid(c) in keep])
        elif listing.form == b"WAVS":
            set_count(listing, [c for c in listing.children if c.cid == b"WAV " and c.data[:16] in keep])
    # Controllers and modulators point at instruments; FMOD crashes on one whose target is gone.
    removed = objects.keys() - keep
    for listing in root.lists():
        if listing.form in (b"CTRS", b"MODS"):
            set_count(listing, [c for c in listing.children if c.cid != b"LCNT" and not mentioned(c, removed)])

    set_instrument_lengths(root, {wave: samples[i].frames_48k for wave, i in wave_sample.items()})
    for listing in root.lists():
        if listing.form == b"WAVS":
            for chunk in listing.children:
                if chunk.cid == b"WAV ":
                    set_waveform_sample(chunk, wave_sample[chunk.data[:16]])
    hashes = root.find(b"HASH")
    if hashes and (rows := hash_rows(hashes)):
        set_hash_rows(hashes, [row for row in rows if row[:16] in keep])
    set_bank_guid(root, new_guid(slug, label, "bank"))
    root.children = [c for c in root.children if c.cid != b"SND "]

    # Private GUIDs for everything but the published events, so that nothing vanilla ends up
    # sharing these copies.
    renames = {guid: new_guid(slug, label, guid.hex()) for guid in keep if guid not in wanted}
    renames.update({e.guid: e.publish_as for e in events if e.publish_as != e.guid})
    return attach_samples(swap_guids(root.pack(), renames), build_fsb5(samples, new_guid(slug, label, "fsb")))


# --- clean events ------------------------------------------------------------------------


def renamed_copy(chunk: Chunk, renames: dict[bytes, bytes]) -> Chunk:
    if chunk.children is None:
        return Chunk(chunk.cid, swap_guids(chunk.data, renames))
    return Chunk(chunk.cid, form=chunk.form, children=[renamed_copy(c, renames) for c in chunk.children])


def build_clean_bank(source: bytes, template: bytes, bus: bytes, sounds: list[tuple[bytes, Sample]],
                     slug: str) -> bytes:
    """A bank of events that play a file as authored: no vanilla timing, pitch or effects.

    For each (GUID, sample), the template's objects (event, timeline, instrument, waveform
    and three private buses) are copied, routed straight to `bus` at 0 dB.
    """
    root = parse_bank(source)
    objects = index_objects(root)
    if template not in objects:
        raise SoundModError("the game's template event is missing from its bank")
    used = sorted(closure([template], {guid: chunk for guid, (_, chunk) in objects.items()}))
    if sorted(objects[g][0] for g in used) != [b"EVTS", b"GBSS", b"IBSS", b"MBSS", b"TLNS", b"WAIS", b"WAVS"]:
        raise SoundModError("the game's template event is not the simple event this tool expects")
    input_bus = next(objects[g][1] for g in used if objects[g][0] == b"IBSS")
    mixer_bus = input_bus.find(b"IBSB").data[18:34]  # where the template sends its sound
    hashes = root.find(b"HASH")
    template_hashes = {row[:16]: row[16:] for row in hash_rows(hashes)}

    copies: dict[bytes, list[Chunk]] = {}  # list form -> objects
    waveforms, rows = [], []
    for index, (event_guid, sample) in enumerate(sounds):
        renames = {g: new_guid(slug, "clean", event_guid.hex(), g.hex()) for g in used}
        renames[template] = event_guid
        for guid in used:
            form, entry = objects[guid]
            clone = renamed_copy(entry, renames)
            if form == b"IBSS":
                routing = clone.find(b"IBSB")
                routing.data = routing.data.replace(mixer_bus, bus)
            if form in (b"IBSS", b"GBSS", b"MBSS"):
                set_volume(clone, 0.0)
            elif form == b"WAVS":
                set_waveform_sample(clone, index)
                waveforms.append((clone, sample))
            if guid in template_hashes:
                rows.append(renames[guid] + template_hashes[guid])
            copies.setdefault(form, []).append(clone)

    for listing in next(c for c in root.children if c.form == b"PROJ").children:
        if listing.children is not None:
            set_count(listing, copies.get(listing.form, []))
    set_hash_rows(hashes, rows)
    set_bank_guid(root, new_guid(slug, "clean", "bank"))
    set_instrument_lengths(root, {entry_guid(wave): sample.frames_48k for wave, sample in waveforms})
    root.children = [c for c in root.children if c.cid != b"SND "]
    return attach_samples(root.pack(),
                          build_fsb5([sample for _, sample in sounds], new_guid(slug, "clean", "fsb")))


# --- the strings bank: names for new events ----------------------------------------------


def build_stdt(paths: dict[str, bytes]) -> bytes:
    """FMOD's path table: a radix tree of nodes, then GUIDs, node text, leaf and parent indices."""
    guids = sorted(set(paths.values()), key=lambda g: (struct.unpack("<IHH", g[:8]), g[8:]))
    guid_of = {path.encode("utf-8") + b"\0": guids.index(guid) for path, guid in paths.items()}

    def children_of(keys: list[bytes], depth: int) -> list[tuple]:
        """(text, its own children or None, GUID index if a leaf) for keys sharing `depth` bytes."""
        groups: dict[int, list[bytes]] = {}
        for key in keys:
            groups.setdefault(key[depth], []).append(key)
        children = []
        for first, group in sorted(groups.items()):
            if first == 0:  # a name that ends here
                children.append((b"\0", None, guid_of[group[0]]))
                continue
            end = depth + 1
            while all(k[end] != 0 for k in group) and len({k[end] for k in group}) == 1:
                end += 1
            text = group[0][depth:end]
            if len(group) == 1 and group[0][end] == 0:
                children.append((text, None, guid_of[group[0]]))
            else:
                children.append((text, children_of(group, end), None))
        return children

    no_index = 0xFFFFFF
    # Breadth first, so that the children of every node sit next to each other.
    queue = [(b"", children_of(list(guid_of), 0), None, no_index)]
    nodes, parents, blob, leaf_of = [], [], b"", [0] * len(guids)
    for index, (text, children, leaf, parent) in enumerate(queue):  # grows while it is walked
        offset = no_index
        if text not in (b"", b"\0"):  # only the root and end-of-name nodes have no text
            offset = len(blob)
            blob += text + b"\0"
        if children is None:
            word = leaf
            leaf_of[leaf] = index
        else:
            word = len(queue) | (len(children) << 24)
            queue += [(*child, index) for child in children]
        nodes.append(struct.pack("<II", offset | ((text[0] if text else 0) << 24), word))
        parents.append(parent)
    if len(blob) > 0x7FFF or len(nodes) > 0x3FFF:
        raise SoundModError("too many new events for one strings bank")

    def u24_array(values: list[int]) -> bytes:
        return struct.pack("<H", len(values)) + b"".join(v.to_bytes(3, "little") for v in values)

    return (struct.pack("<IHH", 1, len(nodes) * 2 + 1, 8) + b"".join(nodes)
            + struct.pack("<HH", len(guids) * 2 + 1, 16) + b"".join(guids)
            + struct.pack("<H", len(blob)) + blob + u24_array(leaf_of) + u24_array(parents))


def build_strings_bank(template: bytes, paths: dict[str, bytes], slug: str) -> bytes:
    root = parse_bank(template)
    root.find(b"STDT").data = build_stdt(paths)
    set_bank_guid(root, new_guid(slug, "strings"))
    return root.pack()


def add_strings_bank(banks: dict[str, bytes], fmod: Fmod, added: dict[str, bytes], slug: str) -> None:
    """New events need their names in a strings bank of their own."""
    if added:
        template = (fmod.banks_dir / "Master Bank.strings.bank").read_bytes()
        banks[f"{slug}.strings.bank"] = build_strings_bank(template, added, slug)


# --- the mod -----------------------------------------------------------------------------


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_").lower()


def file_prefix(name: str) -> str:
    slug = slugify(name)
    if not slug:
        raise SoundModError("give the files a name with --name")
    return slug


def enclosing_mod(folder: Path) -> Path | None:
    """The mod that `folder` is, or is inside."""
    return next((p for p in (folder, *folder.parents)
                 if (p / "descriptor.mod").is_file() or (p.parent / f"{p.name}.mod").is_file()), None)


def mod_folder(path: Path) -> Path:
    mod = enclosing_mod(path.resolve()) if path.is_dir() else None
    if mod is None:
        raise SoundModError(f"not a mod folder (no descriptor.mod): {path}. Pass your mod's folder with --mod")
    return mod


class ModSounds:
    """The files this tool owns inside a mod, all named after `slug`."""

    def __init__(self, mod: Path, slug: str):
        self.mod, self.slug = mod, slug
        self.audio2 = mod / "sound" / f"00_{slug}.audio2"
        self.banks = mod / "sound" / f"{slug}_banks"
        self.hooks = mod / "common" / "on_action" / f"{slug}_sounds.txt"

    def check_ours(self) -> None:
        """Writing replaces the banks and the on_action file: stop if this tool did not make them."""
        theirs = None
        if not self.audio2.exists() and any(self.banks.glob("*.bank")):
            theirs = self.banks
        elif self.hooks.exists() and HOOKS_HEADER not in self.hooks.read_text(encoding="utf-8-sig", errors="replace"):
            theirs = self.hooks
        if theirs:
            raise SoundModError(f"{theirs} is already in the mod and was not made by this tool; pick another --name")

    def write_banks(self, banks: dict[str, bytes]) -> list[Path]:
        """Replace the banks with these (file name -> contents). Returns what was written."""
        self.check_ours()
        self.banks.mkdir(parents=True, exist_ok=True)
        # The game reads every sound/*.audio2. "00_" sorts ahead of the vanilla init.audio2, and
        # the first bank to define an event is the one FMOD plays. Written before the banks,
        # it also marks them as ours should one of those writes fail.
        self.audio2.write_text(f'load_banks = {{ "sound/{self.slug}_banks" }}\n', encoding="utf-8")
        for stale in self.banks.glob("*.bank"):
            stale.unlink()
        written = []
        for name, data in banks.items():
            (self.banks / name).write_bytes(data)
            written.append(self.banks / name)
        return [*written, self.audio2]

    def write_hooks(self, sounds: list[Sound]) -> None:
        """The on_actions that play the sounds named after a moment; no file if there are none."""
        blocks = [f"{HOOKS_HEADER} The game plays these for the player's country only."]
        for sound in (s for s in sounds if s.moment):
            hook = f"{self.slug}_{sound.name}"
            blocks.append(f"{sound.moment} = {{\n\ton_actions = {{ {hook} }}\n}}\n"
                          f'{hook} = {{\n\teffect = {{ play_sound_effect = "{sound.event}" }}\n}}')
        if len(blocks) == 1:
            self.hooks.unlink(missing_ok=True)
            return
        self.hooks.parent.mkdir(parents=True, exist_ok=True)
        self.hooks.write_text("\n".join(blocks) + "\n", encoding="utf-8-sig")


# --- which sound a name means ------------------------------------------------------------


def used_events(roots: list[Path]) -> dict[str, str]:
    """Event path -> one file that refers to it. An event nothing refers to never plays."""
    reference = re.compile(rb"event:/[A-Za-z0-9_./\-]+(?: [A-Za-z0-9_./\-]+)*")
    found: dict[str, str] = {}
    for root in roots:
        for sub in ("common", "events", "decisions", "gfx", "gui", "dlc", "music", "setup", "map_data"):
            for path in sorted((root / sub).rglob("*")):
                if path.suffix.lower() in (".txt", ".gui", ".asset") and path.is_file():
                    for match in reference.findall(path.read_bytes()):
                        found.setdefault(match.decode("latin1").rstrip(". "), path.relative_to(root).as_posix())
    return found


@functools.cache
def game_events(game: Path) -> dict[str, str]:
    """used_events of the game itself, read once per run: it never changes."""
    print("Reading the game's files (slow the first time)...", flush=True)
    return used_events([game / "game", game / "jomini"])


def short_names(event: str) -> list[str]:
    """The file names that stand for a vanilla event, longest first."""
    leaf = event.rsplit("/", 1)[1].lower().replace(" ", "_")
    prefixes = ("sfx_", "sfx_ui_", "sfx_ui_generic_")
    return [leaf, *(leaf.removeprefix(p) for p in prefixes if leaf.startswith(p))]


def replaceable(events: Iterable[str], used: Container[str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """(file name -> the event it replaces, ambiguous file name -> the candidates)."""
    by_name: dict[str, list[str]] = {}
    for event in sorted(events):
        if event in used:
            for name in short_names(event):
                by_name.setdefault(name, []).append(event)
    return ({name: found[0] for name, found in by_name.items() if len(found) == 1},
            {name: found for name, found in by_name.items() if len(found) > 1})


# --- a folder of sounds ------------------------------------------------------------------


def audio_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)


def plan_folder(files: list[Path], events: Iterable[str], used: Container[str], slug: str) -> list[Sound]:
    """Decide from each file name what the sound is for."""
    replaces, ambiguous = replaceable(events, used)
    vanilla_names = {name for event in events for name in short_names(event)}
    sounds: dict[str, Sound] = {}  # by event
    for path in files:
        name = slugify(path.stem)
        if not name:
            raise SoundModError(f"{path.name}: give the file a name with letters in it")
        if name in ambiguous:
            options = ", ".join(event.rsplit("/", 1)[1] for event in ambiguous[name])
            raise SoundModError(f"{path.name}: could mean several game sounds, rename it to one of: {options}")
        if name in replaces:
            sound = Sound(path, name, replaces[name], replaces=True)
        elif name.startswith("on_") and name not in MOMENTS:
            raise SoundModError(f"{path.name}: unknown game moment; the known ones are {', '.join(MOMENTS)}")
        else:
            sound = Sound(path, name, f"event:/MOD/{slug}/{name}", moment=MOMENTS.get(name),
                          unused_by_game=name in vanilla_names)
        if sound.event in sounds:
            raise SoundModError(f"{path.name} and {sounds[sound.event].file.name} are for the same sound")
        sounds[sound.event] = sound
    return list(sounds.values())


def build_folder(fmod: Fmod, folder: Path, out: ModSounds, game: Path, volume_db: float) -> list[Sound]:
    """Add the sounds in `folder` to the mod. Nothing is written until everything is built."""
    files = audio_files(folder)
    if not files:
        raise SoundModError(f"no audio files ({', '.join(AUDIO_SUFFIXES)}) in {folder}")
    used = {**used_events([out.mod]), **game_events(game)}
    sounds = plan_folder(files, fmod.events, used, out.slug)

    clean: list[tuple[bytes, Sample]] = []
    mixed: list[Override] = []
    added: dict[str, bytes] = {}
    for sound in sounds:
        vanilla = fmod.events.get(sound.event)
        if vanilla:
            guid = vanilla.guid
            # A looping, positional or parameter-driven sound needs the game's own event to
            # keep behaving, and music has to stay on the music volume slider.
            sound.game_mixing = not sound.event.startswith("event:/SFX/") or not fmod.is_simple(guid)
        else:
            guid = added[sound.event] = new_guid(out.slug, "event", sound.event)
        sample = fmod.decode(sound.file)
        if sound.game_mixing:
            mixed.append(Override(guid, guid, sound.event, samples=[sample]))
        else:
            clean.append((guid, compensate(sample, volume_db)))

    out.check_ours()
    banks: dict[str, bytes] = {}
    if clean:
        template = fmod.events[CLEAN_TEMPLATE]
        banks[f"{out.slug}.bank"] = build_clean_bank(template.banks[0].read_bytes(), template.guid,
                                                     fmod.bus_guid(CLEAN_BUS), clean, out.slug)
    for number, override in enumerate(mixed):
        source = fmod.events[override.name].banks[0].read_bytes()
        banks[f"{out.slug}_mixed{number}.bank"] = build_event_bank(source, [override], out.slug, f"mixed{number}")
    add_strings_bank(banks, fmod, added, out.slug)
    out.write_banks(banks)
    out.write_hooks(sounds)
    return sounds


def describe(sound: Sound) -> str:
    if sound.replaces:
        how = ("with the game's own mixing (music, looping, positional or game-controlled sound)"
               if sound.game_mixing else "as you made it")
        return f"replaces {sound.event}, {how}"
    if sound.moment:
        return f"new sound, plays for the player at {sound.moment}"
    note = "the game never plays its own sound of this name, so this is a " if sound.unused_by_game else ""
    return f'{note}new sound; play it with  play_sound_effect = "{sound.event}"  or  clicksound = "{sound.event}"'


def make(fmod: Fmod, folder: Path, mod: Path | None, slug: str | None, game: Path,
         volume_db: float = 0.0) -> None:
    folder = folder.resolve()
    if not folder.is_dir():
        raise SoundModError(f"not a folder: {folder}")
    mod = mod_folder(mod or folder)
    sounds = build_folder(fmod, folder, ModSounds(mod, file_prefix(slug or mod.name)), game, volume_db)
    report = "\n".join(f"{sound.file.name}: {describe(sound)}" for sound in sounds)
    print(report)
    (folder / "_sounds.txt").write_text(f"Added to {mod}\n\n{report}\n", encoding="utf-8")
    print(f"\n{len(sounds)} sound(s) added to {mod}\nRestart the game to hear changes.")


def print_names(fmod: Fmod, game: Path) -> None:
    used = game_events(game)
    unique, _ = replaceable(fmod.events, used)
    shortest: dict[str, str] = {}  # event -> the shortest file name for it
    for name, event in unique.items():
        if event not in shortest or len(name) < len(shortest[event]):
            shortest[event] = name
    print("Name a file like this to replace that game sound:\n")
    heading = None
    for event, name in sorted(shortest.items()):
        folder = event.rsplit("/", 1)[0]
        if folder != heading:
            heading = folder
            print(f"\n  {folder.removeprefix('event:/')}")
        print(f"    {name:44} used in {used[event]}")
    print("\nName a file like this to add a sound at a game moment:\n")
    for name, moment in MOMENTS.items():
        print(f"    {name:44} {moment}")
    print("\nAny other name becomes a new sound you can play from script or GUI.")


# --- sound lists -------------------------------------------------------------------------


def parse_sound_list(text: str, base: Path) -> list[ListEntry]:
    """Lines of `event:/... [like event:/...] = file[, file]`; files are relative to `base`."""
    entries = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"(event:/\S.*?)(?:\s+like\s+(event:/\S.*?))?\s*=\s*(.+)", line)
        if not match:
            raise SoundModError(f"line {number}: expected 'event:/... [like event:/...] = file[, file]'")
        name, like, files = match.groups()
        entries.append(ListEntry(name.strip(), like and like.strip(),
                                 [base / f.strip().strip('"') for f in files.split(",") if f.strip()]))
    if not entries:
        raise SoundModError("the sound list is empty")
    return entries


def plan_list(entries: list[ListEntry], events: dict[str, GameEvent],
              slug: str) -> dict[tuple[Path, int], list[Override]]:
    """Group the requested events by (vanilla bank to copy, which copy of it)."""
    banks: dict[tuple[Path, int], list[Override]] = {}
    seen = set()
    for entry in entries:
        name, source = entry.name, entry.like or entry.name
        if name in seen:
            raise SoundModError(f"{name} is listed twice")
        seen.add(name)
        if source not in events:
            hint = "" if entry.like else " (to add a new sound, write: NAME like EXISTING = file)"
            raise SoundModError(f"no vanilla event {source}{hint}")
        if not entry.like and not has_audio(events[name].banks[0].read_bytes(), events[name].guid):
            source = DEFAULT_TEMPLATE
            print(f"  note: {name} is silent in vanilla; it will be mixed like {source}")
        template = events[source]
        bank = template.banks[0]
        if not has_audio(bank.read_bytes(), template.guid):
            raise SoundModError(f"{name}: {source} has no audio, pick another event after 'like'")
        publish_as = events[name].guid if name in events else new_guid(slug, "event", name)
        # One copy of a bank per template event: two events made from it cannot share a bank.
        copy = 1
        while any(o.guid == template.guid for o in banks.get((bank, copy), [])):
            copy += 1
        banks.setdefault((bank, copy), []).append(Override(template.guid, publish_as, name, entry.files))
    return banks


def build_list(fmod: Fmod, entries: list[ListEntry], out: ModSounds) -> list[Path]:
    """Add the events of a sound list to the mod, mixed like their vanilla templates."""
    plan = plan_list(entries, fmod.events, out.slug)
    out.check_ours()
    banks: dict[str, bytes] = {}
    for (source, copy), overrides in plan.items():
        for override in overrides:
            override.samples = [fmod.decode(f) for f in override.files]
        stem = f"{out.slug}_{source.stem.replace(' ', '_')}{copy if copy > 1 else ''}"
        banks[f"{stem}.bank"] = build_event_bank(source.read_bytes(), overrides, out.slug, stem)
    added = {o.name: o.publish_as for overrides in plan.values() for o in overrides if o.name not in fmod.events}
    add_strings_bank(banks, fmod, added, out.slug)
    return out.write_banks(banks)


# --- double-click and drag and drop ------------------------------------------------------


def ask(prompt: str) -> str:
    """One line from the user, without the quotes Windows puts around a dragged path."""
    return input(prompt).strip().strip('"\'').strip()


def choose_folders(fmod: Fmod, game: Path, dropped: str | None) -> tuple[Path, Path]:
    """(sound folder, mod folder), asking only for what cannot be worked out."""
    here = Path(__file__).resolve().parent
    folder = dropped
    if not folder and enclosing_mod(here):
        folder = here  # the script sits in a mod's sound folder
        if not audio_files(here):
            print(NAMES_HELP)
    elif not folder:
        print(NAMES_HELP)
        while not folder:
            folder = ask("Drag your folder of sounds here and press Enter\n"
                         "(or just press Enter for every file name you can use): ")
            if not folder:
                print_names(fmod, game)
    folder = Path(folder).resolve()
    mod = enclosing_mod(folder)
    while mod is None:
        answer = ask("Drag your mod's folder here and press Enter: ")
        if answer:
            mod = enclosing_mod(Path(answer).resolve())
            if mod is None:
                print("That is not a mod folder (no descriptor.mod).")
    return folder, mod


def interactive(dropped: str | None) -> int:
    """Double-clicked, or a folder dropped on the file. Stays open to build again."""
    print("Add sounds to your Imperator: Rome mod\n")
    code = 1
    try:
        game = find_game()
        while game is None:
            game = game_root(Path(ask("Where is Imperator: Rome installed? Drag its folder here: ")))
        fmod = Fmod(game)
        folder, mod = choose_folders(fmod, game, dropped)
        while True:
            try:
                make(fmod, folder, mod, None, game)
                code = 0
            except (SoundModError, OSError) as error:
                print(f"\nerror: {error}")
                code = 1
            while ask("\nPress Enter to build again, type names to list file names, "
                      "or close this window: ").lower() == "names":
                print_names(fmod, game)
            print()
    except (EOFError, KeyboardInterrupt):
        return code
    except (SoundModError, OSError) as error:
        print(f"\nerror: {error}")
    except Exception:  # keep the window open so the problem can be reported
        traceback.print_exc()
    try:
        input("\nPress Enter to close.")
    except (EOFError, KeyboardInterrupt):
        pass
    return 1


# --- command line ------------------------------------------------------------------------


def run_make(fmod: Fmod, args: argparse.Namespace) -> None:
    make(fmod, args.folder, args.mod, args.name, args.game, args.volume)


def run_names(fmod: Fmod, args: argparse.Namespace) -> None:
    print_names(fmod, args.game)


def run_list(fmod: Fmod, args: argparse.Namespace) -> None:
    for name, event in sorted(fmod.events.items()):
        if args.filter.lower() in name.lower():
            print(f"{name}    [{', '.join(bank.name for bank in event.banks)}]")


def run_build(fmod: Fmod, args: argparse.Namespace) -> None:
    mod = mod_folder(args.mod)
    out = ModSounds(mod, file_prefix(args.name or mod.name))
    entries = parse_sound_list(args.sounds.read_text(encoding="utf-8-sig"), args.sounds.parent)
    for path in build_list(fmod, entries, out):
        print(f"wrote {path} ({path.stat().st_size:,} bytes)")


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--game", type=Path, help="Imperator install folder (found through Steam by default)")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("make", help="add a folder of audio files to your mod")
    command.set_defaults(run=run_make)
    command.add_argument("folder", type=Path)
    command.add_argument("--mod", type=Path, help="your mod's folder (not needed if the sounds are inside it)")
    command.add_argument("--name", help="unique prefix for the files and new sound names")
    command.add_argument("--volume", type=float, default=0.0, help="dB louder (+) or quieter (-) than the files")

    command = commands.add_parser("names", help="show the file names that replace game sounds or hook game moments")
    command.set_defaults(run=run_names)

    command = commands.add_parser("list", help="show vanilla sound event names")
    command.set_defaults(run=run_list)
    command.add_argument("filter", nargs="?", default="")

    command = commands.add_parser("build", help="add the sounds in a sound list to your mod")
    command.set_defaults(run=run_build)
    command.add_argument("sounds", type=Path, help="sound list file")
    command.add_argument("--mod", type=Path, required=True, help="the mod's folder")
    command.add_argument("--name", help="unique prefix for the files (default: the mod folder's name)")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if sys.platform != "win32" or struct.calcsize("P") < 8:
        print("error: this needs 64-bit Python on Windows (it uses the game's 64-bit FMOD DLLs)")
        return 1
    if not argv or (len(argv) == 1 and Path(argv[0]).is_dir()):
        return interactive(argv[0] if argv else None)
    args = argument_parser().parse_args(argv)
    try:
        args.game = args.game or find_game()
        if args.game is None:
            raise SoundModError("Imperator: Rome was not found; say where with --game")
        args.run(Fmod(args.game), args)
    except (SoundModError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
