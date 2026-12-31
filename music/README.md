# Additional Omniluxia music

These recordings must be supplied locally. The importer never downloads music.

| Recording | Destination | Playback |
| --- | --- | --- |
| The Legend of Kvothe — Scott Buckley | `the_legend_of_kvothe.ogg` | Tavern |
| Eidolon — Scott Buckley | `eidolon.ogg` | General world soundtrack |
| Arcadia — Kevin MacLeod | `arcadia.ogg` | General world soundtrack |
| Helios — Scott Buckley | `helios.ogg` | General world soundtrack |
| Pathfinder — Scott Buckley | `pathfinder.ogg` | Arena, city/tribal/rival duels in the arena, jousts |
| Juggernaut — Scott Buckley | `juggernaut.ogg` | General world soundtrack |
| Medieval Festival Noise — Zorgoball | `medieval_festival_noise.ogg` | A city visited during a festival |

From the mod root, import supplied files (MP3, WAV, or Ogg Vorbis):

```powershell
python music/import_tracks.py --kvothe "C:\path\kvothe.mp3" --eidolon "C:\path\eidolon.mp3" --arcadia "C:\path\arcadia.mp3" --helios "C:\path\helios.mp3" --pathfinder "C:\path\pathfinder.mp3"
```

To add Juggernaut after the initial batch, run:

```powershell
python music/import_tracks.py --juggernaut "C:\path\Juggernaut.mp3"
```

The festival recording is 40 seconds long and the game plays a venue track once, so
its import lays ten passes end to end (about six minutes), crossfaded, and raises it
5 dB. Always import it from the original recording, not from the file in this folder:

```powershell
python music/import_tracks.py --festival "C:\path\medieval_festival_noise.ogg"
```

Conversion uses FFmpeg (on PATH, or the installed imageio-ffmpeg package).
The encoding setting is Ogg Vorbis quality 6, variable bitrate (nominally
192 kb/s for stereo). Source sample rate and channel count are preserved.
The initial five supplied recordings produced 44.1 kHz stereo Ogg files totaling
27.70 MB, down from 47.19 MB of MP3 inputs (41.3% smaller). Each output was
fully decoded without errors. This is a quality/size compromise for game music;
transcoding cannot improve the source recording's fidelity.
Existing Ogg Vorbis inputs are copied without re-encoding, except the festival loop. Existing destination
recordings are never overwritten. Alternatively, put Ogg Vorbis files with the
destination names above in this directory and run `python music/import_tracks.py`.
Restart Imperator after imports. `python music/import_tracks.py --check` reports
missing files without changing anything.

Only supplied recordings are registered. Missing files cannot cause missing-audio
errors or interrupt the existing soundtrack. Generated outputs are
`music/omni_additional_music.txt` and `gui/omni_venue_music.gui`.

The local HUD controller watches the same country variables that open the tavern,
arena and joust windows. Pathfinder takes priority over tavern music if variables
overlap. Switching tabs, rounds or stages does not restart a track. Venue tracks
have zero automatic-selection weight, and play once on entry. At the end of a
long visit, normal soundtrack selection can resume after the track finishes.
Leaving the last venue stops its track and resets automatic music selection;
this does not restore the interrupted song's exact timestamp. Volume is unchanged.
The festival track plays while a city that is holding a harvest festival, a trade fair
or a signature feast is being visited: on the map, in its market, library, guild, mage
tower, academy and chariot race, and through the events that lead back to the map. The
tavern, arena and joust keep their own music. Funerals and the five feasts that are
kept in silence have none (`omni_festival_has_music`).
Chariot races outside a festival, and battlefield/mage-duel event popups are not venue windows and
are not covered by these hooks.

The command bridge and lifecycle still need an in-game check with the real files:

1. Test with debug mode disabled; enter/leave a tavern while paused and unpaused.
2. Change tavern tabs and play a hand; music should not restart.
3. Visit arena, city/rival duel and joust; Pathfinder should replace world music.
4. Switch venues directly; the new venue should win without a second reset.
5. Exit via close buttons, scripted cleanup, and return to menu; check recovery.
6. Run `event omni_festival.92` (harvest), `.93` (fair) or `.94` (feast) in the console:
   the festival track should start with the announcement, carry on across the map and
   the market, and stop when the city is closed. `.91` (funeral) should stay silent.
7. Verify the three world tracks appear during normal soundtrack selection.
8. Open Credits from the main menu and check the music section at the beginning.

Attribution for all eleven externally credited tracks is in `ATTRIBUTION.md` and
the main menu's Credits roll (`credits.txt`, before the preserved game credits).
