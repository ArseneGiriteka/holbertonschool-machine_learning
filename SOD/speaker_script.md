# FC 27: 0.1 seconds after you press Shoot (speaker script)

Target: 5:00. About 460 spoken words (roughly 3.5 minutes at a calm pace), leaving about 1.5 minutes for the clip, the live demo and pauses.
The same text is in the speaker notes of each slide.

| # | Slide | Time |
|---|-------|------|
| 1 | Cover | 0:00–0:10 |
| 2 | Hook (clip) | 0:10–0:30 |
| 3 | Stop 1 · Input | 0:30–1:10 |
| 4 | Stop 2 · Network | 1:10–2:00 |
| 5 | Stop 3 · Engine | 2:00–2:50 |
| 6 | Stop 4 · AI | 2:50–3:35 |
| 7 | Stop 5 · Data (live demo) | 3:35–4:30 |
| 8 | Close | 4:30–5:00 |

---

**1. Cover (0:00–0:10)**
Hi, I'm Arsène. Everyone in this room has pressed Shoot in FC thousands of times. Today I want to show you what actually happens in the tenth of a second after you press it.

**2. Hook (0:10–0:30)**
*[Click the clip to play it (about 8 seconds). Click again to pause it around the 3-second mark, just after the ball leaves the boot.]*
Right here, between my thumb pressing the button and the ball leaving the boot, the game did five different jobs. Let's follow that one button press through all five.

**3. Input (0:30–1:10)**
Stop one: your controller. The game runs at 60 frames per second. That means every 16.7 milliseconds it has to read your input, move all 22 players and the ball one step forward, and draw a new image. When people complain about "input lag", they mean how many of those frames pass before your button press shows on screen. Even a few frames is something good players can feel.

**4. Network (1:10–2:00)**
Stop two: online. In an online match your shot has to travel to a server and on to your opponent, and that takes tens of milliseconds each way. If the game waited for the answer, everything would feel slow. So your console predicts: it shows your shot immediately. Then the server, which has the final say, checks what really happened. When they disagree, the game corrects itself, and that's the moment you swear the ball was in. It isn't scripting. It's latency.

**5. Engine (2:00–2:50)**
Stop three: the engine. FC runs on Frostbite, EA's own engine, which the series has used since FIFA 17. Two things happen here. Physics: the ball's speed, spin and bounce are recalculated every frame. Animation: players don't just replay one fixed clip. With HyperMotion, its animation technology since FIFA 22, EA captures how real footballers move and uses machine learning to choose and blend the animation that fits the exact situation. That's why the same shot never looks exactly the same twice.

**6. AI (2:50–3:35)**
Stop four: the AI. The keeper and the defenders run a loop, over and over. Perceive: where's the ball, where are the attackers? Decide: dive, step out, or stay? Act: play the matching animation. And in FC 27, EA turned this loop down for defenders: in Competitive gameplay, AI-controlled defenders make fewer automatic tackles, so the defender you control has to do more of the work.

**7. Data, live demo (3:35–4:30)**
Stop five: data. Every decision we just saw depends on player ratings: thousands of players, each with dozens of stats. So I asked: can a simple model guess a player's overall rating from six main stats?
*[Run `python3 rating_demo.py data/players.csv`. It takes about 5 seconds. The next slide is the backup screenshot: skip it if the demo worked, show it if it failed.]*
A plain linear regression gets within about 2.8 points on average, on players it never saw during training. The stat with the biggest weight is dribbling, and pace barely matters once you know the others. But look at the stars: Ronaldo is a 90 in the game and the model says 78. That's because a rating depends on position, and six numbers can't see that. So ratings are close to a formula, just not a single one.

**8. Close (4:30–5:00)**
So in one tenth of a second: input, network, engine, AI and data. Next time you lose to a last-minute goal, blame latency, not the ref. Thanks! Any questions?

---

## Before the presentation

- [x] Player data: `data/players.csv`, a public copy of the Kaggle FIFA player dataset ([source](https://huggingface.co/datasets/jsulz/FIFA23)). The demo uses FIFA 23, the newest version in the file (16,467 outfield players).
- [x] Real demo numbers are in slide 7 and in the script above (±2.8 points, R² 0.74, dribbling has the biggest weight).
- [x] Backup screenshot of the demo output: `media/demo_output.png`. Show it if the live run fails.
- [x] Goal clip is on slide 2 (cropped to the TV, converted to H.264; backup copy in `media/goal.mp4`). It starts on a click and plays muted.
- [x] FC 27 facts checked against EA's [Gameplay Deep Dive](https://www.ea.com/games/ea-sports-fc/fc-27/news/pitch-notes-fc27-gameplay-deep-dive) (29 July 2026). Frostbite and HyperMotion are presented as series technology (since FIFA 17 and FIFA 22), since FC 27's notes don't mention them. The AI slide uses FC 27's real change: fewer auto-tackles in Competitive gameplay.
- [ ] Rehearse with a timer at least twice. If you run long, cut the AI slide first.

## Likely questions

- **"Is the game scripted / is there momentum?"** EA has always denied it. Most "scripted" moments can be explained by latency and server corrections (slide 4) plus random variation.
- **"Why linear regression and not a neural network?"** The goal is to show that ratings are close to a weighted sum. A simple model you can explain beats a black box in a 1-minute demo.
- **"Why FIFA 23 and not FC 27?"** It's the newest complete dataset that is free to download. EA's FC ratings are only shown on its website, not as a file.
- **"Why skip goalkeepers?"** They're rated on different stats (diving, reflexes...), so they would need their own model.
