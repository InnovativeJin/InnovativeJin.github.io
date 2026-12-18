---
layout: about
title: about
permalink: /
subtitle: M.S. candidate · <a href="https://vig.kist.re.kr">Visual Intelligence Group, KIST</a> · <a href="https://cvlab.yonsei.ac.kr">Computer Vision Lab, Yonsei University</a>

# ── Everything shown on the home page is edited here. ─────────────────────────
# ctas      : the pill buttons under the photo. style: ghost (outline, fills blue on hover) | primary (filled)
# links     : true adds a small GitHub / LinkedIn text row (read from _data/socials.yml)
# research  : the dark tile — headline, one-sentence lead and the guiding questions
# projects  : true shows _bibliography/projects.bib in the groups listed under projects_groups
# ─────────────────────────────────────────────────────────────────────────────

ctas:
  - label: CV
    url: /assets/pdf/Hyukjin_Kim_CV.pdf # opens the PDF; replace the file to update
    style: ghost
  - label: Email
    url: mailto:hyuk_jin@yonsei.ac.kr
    style: ghost
  - label: LinkedIn
    url: https://www.linkedin.com/in/hyukjin-kim-bb3372402
    style: ghost
  - label: GitHub
    url: https://github.com/InnovativeJin
    style: ghost

links: false # the four buttons above cover the profile links; set true for a small GitHub / LinkedIn text row

profile:
  image: prof_pic.jpg
  image_alt: Hyukjin Kim

research:
  headline: Research Interests
  # Mirrors the CV's Research Interests (Dec 2026): lead = direction, body = long-term goal.
  lead: >
    I aspire to investigate how multimodal models can distinguish between actions that
    initially look similar but lead to different outcomes.
  body: >
    My long-term goal is to enable robots to understand the current state of nearby objects,
    predict how their own and people's actions will change that state, and adjust their
    actions to prevent unwanted outcomes.
  questions_intro: Two questions guide this direction.
  questions:
    - How can the relative motion of people and objects reveal the likely outcome of an action?
    - How can that prediction guide the subsequent action?

# Projects: entries in _bibliography/projects.bib, grouped by their `category` field and listed top to bottom.
# Each row shows title + institution + period; the bullet points open with the "Show details" button.
projects_groups:
  - title: Research experience
    category: research
  - title: Capstone
    category: capstone
  - title: Course projects
    category: course
projects: true # entries marked selected={true} in _bibliography/projects.bib
selected_papers: true # papers marked selected={true} in _bibliography/papers.bib
social: false # contact links live in the hero row and the footer

announcements:
  enabled: true
  limit: 5
---

I am an M.S. candidate in the **YU–KIST cooperative graduate program**,<br>
jointly advised by **Dr.&nbsp;Heeseung Choi** at the [Visual Intelligence Group, KIST](https://vig.kist.re.kr),<br>
**Dr.&nbsp;Hyungjoo Jung** at KIST,<br>
and **Prof.&nbsp;Bumsub Ham** at the [Computer Vision Lab, Yonsei University](https://cvlab.yonsei.ac.kr).<br>
My research is conducted at KIST. I am applying to Ph.D. programs for Fall 2027.

At KIST, I have worked on federated domain generalization and text-to-image retrieval for person re-identification, and on [SkillLens](https://skill-lens.net/), a multimodal proficiency-estimation framework accepted as an oral at the [CVPR 2026 Workshop on MOMA](https://sites.google.com/view/moma-cvpr-2026/). I hold a B.S. in Electrical and Electronic Engineering from Yonsei University, where my capstone research on open-vocabulary object detection with Junghyun Park received the Most Popular Award (3rd place) at the 2024 EE-Festival.
