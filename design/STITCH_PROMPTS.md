# GymRec screens for Google Stitch

How to use this file:

1. Open https://stitch.withgoogle.com, start a **Web** project.
2. Paste **Prompt 0 (style)** first, then one screen prompt at a time (1–9) into the same project,
   so every screen shares one look. Regenerate or tweak until you like it.
3. For each screen: **Export → Code** (HTML). Save it as `design/stitch/<number>-<name>.html`
   (e.g. `design/stitch/5-live-workout.html`), plus any images it uses.
4. Tell Claude when the files are there. They get turned into the Django templates in
   `templates/`, keeping the real data, forms and the live-camera code working.

Keep the text labels close to the ones below: the app fills them with real data.

---

## Prompt 0: style (paste first)

> Design a responsive web app called **GymRec**, an AI gym-exercise recognition app: the
> webcam watches you exercise, recognises the exercise, counts repetitions and gives posture
> feedback. Audience: students and gym-goers. Style: modern, clean fitness dashboard, dark
> theme by default with an energetic accent colour (lime green or electric orange), rounded
> cards, generous spacing, clear large numbers for stats, a simple icon set, one sans-serif
> font. Top navigation bar with the logo "GymRec" on the left, links **Dashboard**, **History**
> (and **Reports**, **Admin** for staff), and the user's name + **Log out** on the right.
> Desktop first, but it must also work on a phone (nav collapses to a menu). Use only colours
> that keep text readable.

## Prompt 1: Log in

> Log-in page for GymRec: centred card with the logo, title "Welcome back", subtitle "Log in to
> start a workout and track your progress.", fields **Username** and **Password**, an error
> message area above the fields, a full-width **Log in** button, and a line "No account?
> Create one" linking to sign-up. Optional side panel with an illustration of a person doing
> squats with a skeleton (pose keypoints) drawn over them.

## Prompt 2: Sign up

> Sign-up page in the same style: card titled "Create your account", subtitle "Recognise
> exercises, count reps and get posture feedback.", fields **Name**, **Username**, **Email**,
> **Password**, **Confirm password** (each with room for a help text and an error message),
> a **Create account** button and "Already registered? Log in".

## Prompt 3: Verify email (one-time code)

> Email verification page: envelope icon, title "Check your email", text "We sent a 6-digit
> code to s***@gmail.com. Enter it to activate your account. It expires in 10 minutes.", a
> message area (success / warning / error banners), one large code input for 6 digits, a
> primary **Verify** button, a secondary **Send a new code** button, and small text "Didn't get
> it? Check spam, or wait a minute and send a new code." with a link "Use a different email".

## Prompt 4: Dashboard

> Dashboard after login. Greeting "Hi Riya 👋" and subtitle "Pick an exercise or let the system
> recognise it automatically." with a link "View progress →". A row of 4 stat cards: **This
> week** "3 / 4 sessions vs goal", **Workouts** "47 completed all-time", **Total reps** "1,777
> counted automatically", **Active time** "718 min excluding pauses". A large card **Start a
> workout** ("Camera required · or simulation") with a grid of selectable exercise tiles (emoji
> icon, name, muscle group): Auto-detect (ML recognises it), Squat, Push-up, Bicep Curl, Bench
> Press, Deadlift, Pull-up, Shoulder Press, Lateral Raise, Plank … (22 exercises, scrollable or
> collapsible), and a big **Start workout** button. A card **Recent workouts** listing date and
> time, exercise badges like "Squat × 12", and duration, with "All →".

## Prompt 5: Live workout (the most important screen)

> Live workout screen. Header: "Live workout", "Target: Squat" (or "Mode: auto-detect") and a
> status badge (Ready / Workout active / Paused / Completed).
> Left, large: the webcam video area (16:9) with a pose skeleton drawn on top, small badges on
> it: a red "● REC" with a timer "02:15", "Camera" / "Simulation", and a latency badge "45 ms";
> an overlay message for when the camera is off ("Allow camera access" + text). Below the video:
> buttons **▶ Begin**, **❚❚ Pause**, **▶ Resume**, **■ End workout** (red) and a toggle between
> **Camera** and **Simulation**, plus a small "ML" badge.
> Right column of cards:
> 1. **Current exercise**: emoji icon, exercise name "Squat", "Confidence 92%" with a thin bar.
> 2. **Repetitions (good form only)**: a huge rep counter "12" that pulses on each new rep,
>    then a small list: Perfect reps 9, Not counted 2, Last rep "85/100" (coloured by quality),
>    Joint angle "104°", Session total 12; next to it a vertical range-of-motion bar.
> 3. **Posture feedback**: stacked coloured messages: green "Form looks good — keep going!",
>    amber "Too much forward lean (55°): chest up, brace your core.", blue tips.
> 4. **Activity**: "248 frames" and a scrolling log with time, a level badge (good / info /
>    warning) and a message, e.g. "Rep 12 counted (85/100). Almost: squat deeper…".

## Prompt 6: History & progress

> History page: title "History & progress", a range selector (7 / 30 / 90 days). Two chart cards
> side by side: **Reps per day** (bar chart) and **Form score** (line chart, 0–100 %). A card
> **By exercise** (horizontal bar chart of reps per exercise). A card **Workouts**: a table or
> list of past workouts (date, exercises as badges, reps, form score, duration) with a link to
> each workout's report.

## Prompt 7: Workout report (one workout)

> Report page for one finished workout: back link "← History", title "Workout on Thursday,
> Nov 26", subtitle "11:51 – 12:30 · target Squat · 248 frames analysed", buttons
> **✉ Email report** and **Delete workout** (red). A row of 4 stat cards: Total reps, Active
> time "0:42", Exercises, Est. calories "31 kcal (MET-based)". A table **Exercises** with columns
> Exercise, Reps, Not counted, Form score, Confidence, Time. A card **Feedback timeline**:
> a vertical list of time + level badge + message.

## Prompt 8: Profile

> Profile page: title "Profile", subtitle "Used for calorie estimates and your weekly goal."
> Two cards side by side: **Account** (read-only Username, editable Name and Email with the
> help text "Changing it sends a verification code to the new address.", and a badge
> "✓ Email verified" or "Email not verified") and **Fitness profile** (Height (cm), Weight (kg),
> Fitness goal dropdown, Weekly target (sessions), a checkbox "Email me a report after each
> workout", and a **Save changes** button). Below: a button "✉ Send a verification code to
> you@example.com" for unverified emails.

## Prompt 9: Reports (staff only)

> Admin analytics page "Usage & performance": 4 stat cards (Users, Sessions, Reps counted, Avg
> latency in ms), chart cards **Sessions per day** and **Inference latency**, a table **Model
> storage** (kind, name, version, active, accuracy) and a table **Most active users**.

---

## What has to keep working (for the conversion)

* Every value shown above is filled from the database or by the live page's script
  (`static/js/live.js` updates the live screen ~6 times a second by element id).
* Forms post to Django and need its security token; error messages appear under each field.
* Charts are drawn by Chart.js into `<canvas>` elements.
* Light/dark: say in Stitch if you also want a light version.
