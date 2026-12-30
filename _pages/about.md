---
permalink: /
title: ""
excerpt: ""
author_profile: false
layout: academic
academic_home: true
redirect_from:
  - /about/
  - /about.html
---


<section class="academic-intro" id="about-me" aria-label="About me">
<div class="intro-copy" markdown="1">
<h1>Jiawei Guan</h1>
<p class="intro-role">{{ site.author.bio }}</p>

I am a Ph.D. student in Computer Science at the [School of Information](http://info.ruc.edu.cn/) and the [Key Laboratory of Data Engineering and Knowledge Engineering](http://deke.ruc.edu.cn/), [Renmin University of China](http://www.ruc.edu.cn/), advised by Prof. [Feng Zhang](https://fengzhangcs.github.io/) and Prof. Xiaoyong Du. I received my bachelor's degree in Data Science and Big Data Technology from Renmin University of China in 2022. During my Ph.D. study, I have visited [North Carolina State University](https://www.ncsu.edu/), working with Prof. [Xipeng Shen](https://pictureresearch.github.io/picture_website/xshen5/index.htm), and [National University of Singapore](https://www.nus.edu.sg/), working with Prof. [Bingsheng He](https://www.comp.nus.edu.sg/~hebs/).

My research lies at the intersection of **data compression** and **high-performance AI systems**. I am particularly interested in designing compression-aware algorithms and systems that reduce storage, memory, and computation costs while preserving practical performance on real workloads. My recent work studies compressed-domain text and graph processing, efficient neural network inference on edge devices, and KV cache compression/quantization for large language model training/inference. 
<!-- My work has appeared in top-tier venues including **SIGMOD**, **VLDB**, **ASPLOS**, **NeurIPS**, **WWW**, **TC**, and **TKDE**. -->

{% include academic-contact.html %}
</div>
<img class="intro-portrait" src="{{ '/images/Jiawei.JPG' | relative_url }}" alt="Jiawei Guan" width="168" height="210">
</section>

Research Interests
---

- **Data compression:** compressed-domain computing, homomorphic compression for text processing, rule-based graph compression, time-series compression, and database systems that operate directly on compressed data.
- **High-performance AI systems:** efficient neural network inference, KV cache compression and quantization, LLM inference optimization, edge-device acceleration, and hardware/software co-designed runtime systems.

News
---

<ul class="academic-news">
<li><time datetime="2026-12">Dec 2026</time><span><a href="#pub-tetramla">TetraMLA</a> was accepted to <strong>ASPLOS 2027</strong>.</span></li>
<li><time datetime="2026-12">Dec 2026</time><span><a href="#pub-mu-zero">µ-ZERO</a> was accepted to <strong>ICLR 2027</strong>.</span></li>
<li><time datetime="2026-12">Dec 2026</time><span>Our paper on <a href="#pub-lossless-tensors">losslessly compressed tensor representations</a> was accepted to <strong>Acta Electronica Sinica</strong>.</span></li>
<li><time datetime="2026-11">Nov 2026</time><span><a href="#pub-memrift">MemRift</a> was accepted to <strong>CGO 2027</strong>.</span></li>
</ul>

{% if site.blog_enabled %}
{% include blog-recent.html %}
{% endif %}

<div class="section-heading" id="publications">
<h2 id="selected-publications">Selected Publications</h2>
<a class="all-publications" href="{{ '/publications/' | relative_url }}">View all publications <span aria-hidden="true">→</span></a>
</div>

{% assign selected_papers = site.data.publications | where: 'selected', true %}
{% for paper in selected_papers %}
{% include academic-paper.html paper=paper %}
{% endfor %}

Honors and Awards
---

- **NSFC Basic Research Scheme for PhD Students**, Principal Investigator, 2025--2027.
- **Young Science and Technology Scientists Sponsorship Program by CAST - Doctoral Student Special Plan**, 2025.
- **Gold Medal with the Congratulations of the Jury** (top 5%), Geneva International Exhibition of Inventions, 2025.
- **China National Scholarship**, 2025.
- **Graduate Academic Excellence Scholarship, First Class**, Renmin University of China, 2024.
- **Outstanding Innovative Talents Award**, Renmin University of China, 2023.
- **Outstanding Graduate of Beijing**, 2022.
- **Huawei Kunpeng Scholarship**, Renmin University of China, 2021.

Education
---

- **Ph.D. in Computer Science**, Renmin University of China, Sep. 2022 -- Present. Advisor: Prof. Feng Zhang.
- **B.S. in Data Science and Big Data Technology**, Renmin University of China, Sep. 2018 -- Jun. 2022.

Internship Experience
---

- **Algorithm Intern, Volcano Engine AI Cloud Search, ByteDance, Oct. 2025 -- Jun. 2026.** Worked on category-aware Reranker model design for large-scale search re-ranking. The project models semantic type, similarity, and matching relationships between queries and documents to improve ranking discrimination for complex queries and cross-category retrieval scenarios.


Visiting Experience
---

- **National University of Singapore**, Visiting Scholar, Mar. 2026 -- Jul. 2026. Advisor: Prof. [Bingsheng He](https://www.comp.nus.edu.sg/~hebs/). Research on low-bit KV cache quantization and hardware/software co-designed LLM inference optimization.
- **North Carolina State University**, Visiting Scholar, Jan. 2025 -- Aug. 2025. Advisor: Prof. [Xipeng Shen](https://pictureresearch.github.io/picture_website/xshen5/index.htm). Research on data compression and high-performance AI.

<!-- Invited Talks
---

1. **TREC: Transient Redundancy Elimination-based Convolution.** NeurIPS, Virtual, Nov. 2022. [[Video & Slides](https://slideslive.com/38991872)]
2. **Data Reuse in ML.** North Carolina State University, Virtual, Nov. 2022. -->
