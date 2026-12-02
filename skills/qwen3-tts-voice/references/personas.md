# Voices for personas

A persona is a character an agent plays: a name, a manner, things it knows,
things it can do, and a voice. This page covers the voice in full and gives
the sheet for the rest. The scaffold for a whole persona with a chat account
and a call line is
[create-agentic-personas](https://github.com/AEON-7/create-agentic-personas).

## 1. Two kinds of voice

| | Described voice | Library voice |
| --- | --- | --- |
| Model | `qwen3-tts` | `qwen3-tts-clone` |
| Made from | a sentence or two of description | a reference clip and its transcript |
| Imitates a person | no | whoever is on the clip |
| Reference | none: the voice is invented again for each request, so its sound shifts a little from line to line | one fixed clip, the same for every request |
| Restart to add | no | no. A restart encodes the voice at start, which saves about 80 ms on its first line |

Start every persona with a described voice. Lock it (section 4) once the
user likes it.

## 2. Write the description

Write it like casting notes: **age, gender, accent, pitch, pace, texture,
default mood**. Concrete words beat impressions. One or two sentences.

Descriptions we use, each for a different character:

- `Measured, high-tenor, plain American frontier voice; grave, kindly, story-loving.`
- `Curious, animated, warm Italian-accented Renaissance voice.`
- `Wry, probing, animated elderly male voice; ironic and curious.`
- `Measured, authoritative, dry-witted senior New York business attorney; precise diction, deliberate pace.`
- `Warm, suspenseful, intimate American storyteller voice.`
- `A young Korean woman with a clear, warm, intelligent voice. Calm and kind, speaking fluent English with a light, soft Korean accent, at an unhurried pace with clean articulation.`

The description goes in `instructions`, never in the text to be spoken. The
text is read out literally: a stage direction such as "(whispering)" is
spoken aloud. Shape feeling through wording and punctuation.

## 3. Audition

```bash
python3 scripts/voice.py audition --description "<the description>" --out try-1.wav
```

Play the file to the user (`pw-play`, `aplay`, `afplay`, or `start` on
Windows). Change the words and try again until the user says it fits. Keep
the final description: it is part of the persona.

## 4. Lock the voice

A described voice is made anew for each request. To hold one take for good,
turn it into a library voice. **Ask the user first**: this writes two files
into the voice library.

```bash
python3 scripts/voice.py lock <id> --description "<the description>"
```

It speaks a reference passage of about 60 words once (27 s in our run),
refuses a take whose length does not fit the text, and writes `voices/<id>.wav` and
`voices/<id>.txt`. It cannot hear the take: the user must listen. Run it on
the server's host, or pass `--voices-dir` with a path that reaches the
server's voices folder (with Docker: the folder mounted at `/app/voices`).

Then:

1. Play `voices/<id>.wav` to the user. If they do not like the take, ask,
   then run `lock` again with `--force` to replace it.
2. The voice works at once, with no restart: the server reads the clip on
   first use. In our run on an RTX 5090 the first line in a new voice started
   after 158 ms, and later lines after about 75 ms. A restart
   (`docker restart qwen3-tts` or `systemctl --user restart qwen3-tts`)
   encodes every voice at start; do it only when nobody is using the server.
3. `python3 scripts/voice.py list` must show the id with `clip and transcript`.
4. Speak with it: `{"model": "qwen3-tts-clone", "voice": "<id>", "input": "..."}`.

The id is lower-case letters, digits, `-` or `_`, starting with a letter or
digit, at most 48 characters.

## 5. Clone from a recording

Only with the user's statement that they have the right to the voice: their
own, a licensed one, or a public-domain recording. Never to pass as a real
person.

1. One speaker, no music, no overlap, little noise. Our clips are 28 to
   42 s long; a 9 s clip also worked in a test.
2. Save it as `voices/<id>.wav`.
3. Write **exactly** what is said on the clip into `voices/<id>.txt`.
   Without a transcript the server still accepts the voice, but does not
   encode it at start, and we have not tested the result: always write one.
4. Check with `voice.py list`, then audition with `--voice <id>`. No restart
   is needed.

To try a clip without adding it to the library, send it with the request:
`"ref_audio"` (a path on the server, or a `data:` URL with base64 audio)
and `"ref_text"`.

## 6. What to know about library voices

- **Very short lines are erratic.** A bare "Hmm." came out between 0.4 and
  3.8 s long. An agent that needs short fillers should make each one once,
  check it, and replay the file. matrix-voip-agent does this at start.
- A library voice that has no clip answers `404`. Give every persona that
  uses `qwen3-tts-clone` a clip, or a described voice.
- Two library voices speaking at once wait for each other unless the server
  runs a second copy of the clone model (`settings.md`).

## 7. The persona sheet

Fill this in with the user before you build anything. One sheet per persona.

```
id:            lower-case handle, also the voice id
name:          what it is called
role:          one line: what this persona is for
voice:         described | library, and the description or the clip's source
speaks:        how long and in what manner (calls want one to three short sentences)
knows:         its own corpus: which sources, and that they are public-domain or licensed
can do:        its own skills and tools: only the ones this role needs
will not do:   the guardrail for this role
says it is:    an AI; for a historical figure, an interpretation and not the person
may reach it:  who can message or call it
```

**Give each persona its own knowledge and its own skills, and only those.**
A persona that holds one role's notes and one role's tools stays in
character, picks the right tool, and can be changed without touching the
others. The voice then tells the listener which set of knowledge is
answering.

Three sheets from a working roster, shortened:

```
id: president            role: a statesman to reason with about duty and law
voice: described, "Measured, high-tenor, plain American frontier voice; grave, kindly, story-loving."
speaks: briefly and plainly, with homely stories and dry humour
knows: 1,486 notes from his papers and writings (public domain)
can do: one skill, for its notes
```

```
id: counsel              role: first-pass questions on company law
voice: described, "Measured, authoritative, dry-witted senior New York business attorney; precise diction, deliberate pace."
knows: 154 notes on doctrine, governance, mergers, securities rules and the law of each state
can do: 57 skills: company law by country, formation, registration, forms
will not do: anything but lawful counsel: no fraud, no market manipulation, no insider trading
```

```
id: painter              role: a collaborator for images and sound
voice: library
knows: notes on technique, a catalog of works, a biography
can do: 16 skills: image and video generation, audio production, voice design
will not do: reproduce copyrighted writing; it paraphrases
```

The statesman cannot file a company and the counsel does not paint. That is
the point.

## 8. Put the voice on a persona

In a matrix-voip-agent persona's `.env`:

```bash
# described
VOXTRAL_TTS_MODE=voice_design
VOXTRAL_MODEL=qwen3-tts
VOXTRAL_VOICE_DESCRIPTION="<the description>"

# locked or cloned
VOXTRAL_TTS_MODE=voice_clone
VOXTRAL_MODEL=qwen3-tts-clone
VOXTRAL_VOICE=<id>
```

After changing a persona's voice, delete the `filler-cache/` folder in that
persona's working directory, so the short fixed lines are made again in the
new voice, then restart that persona's agent.

For any other client, the persona's voice is two request fields: `model`
and either `instructions` or `voice` (see `connect.md`).
