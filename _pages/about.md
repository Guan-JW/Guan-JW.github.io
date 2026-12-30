---
permalink: /
title: ""
excerpt: ""
author_profile: true
redirect_from:
  - /about/
  - /about.html
---

About Me
---

I am a Ph.D. student in Computer Science at the [School of Information](http://info.ruc.edu.cn/) and the [Key Laboratory of Data Engineering and Knowledge Engineering](http://deke.ruc.edu.cn/), [Renmin University of China](http://www.ruc.edu.cn/), advised by Prof. [Feng Zhang](https://fengzhangcs.github.io/) and Prof. Xiaoyong Du. I received my bachelor's degree in Data Science and Big Data Technology from Renmin University of China in 2022. During my Ph.D. study, I have visited [North Carolina State University](https://www.ncsu.edu/), working with Prof. [Xipeng Shen](https://pictureresearch.github.io/picture_website/xshen5/index.htm), and [National University of Singapore](https://www.nus.edu.sg/), working with Prof. [Bingsheng He](https://www.comp.nus.edu.sg/~hebs/).

My research lies at the intersection of **data compression** and **high-performance AI systems**. I am particularly interested in designing compression-aware algorithms and systems that reduce storage, memory, and computation costs while preserving practical performance on real workloads. My recent work studies compressed-domain text and graph processing, efficient neural network inference on edge devices, and KV cache compression/quantization for large language model training/inference. 
<!-- My work has appeared in top-tier venues including **SIGMOD**, **VLDB**, **ASPLOS**, **NeurIPS**, **WWW**, **TC**, and **TKDE**. -->

Research Interests
---

- **Data compression:** compressed-domain computing, homomorphic compression for text processing, rule-based graph compression, time-series compression, and database systems that operate directly on compressed data.
- **High-performance AI systems:** efficient neural network inference, KV cache compression and quantization, LLM inference optimization, edge-device acceleration, and hardware/software co-designed runtime systems.

News
---

<div class="news-container" markdown="1" tabindex="0" role="region" aria-labelledby="news">

- 🎉 **2026.12:** Our paper [TetraMLA: A Runtime for Direct INT4 Multi-Head Latent Attention on Tensor Cores](#pub-tetramla) was accepted to **ASPLOS 2027**.
- 🎉 **2026.12:** Our paper [µ-ZERO: ZERO-ANCHORED LOG COMPANDING FOR KV CACHE QUANTIZATION](#pub-mu-zero) was accepted to **ICLR 2027**.
- 🎉 **2026.12:** Our paper [Losslessly Compressed Tensor Representations and Storage System Optimization for Large Language Model Inference](#pub-lossless-tensors) was accepted to **Acta Electronica Sinica**.
- 🎉 **2026.11:** Our paper [MemRift: A Runtime for Efficient Lossless Compression in On-Device LLM Learning with Unified Memory](#pub-memrift) was accepted to **CGO 2027**.

- 🔥 **2026.10:** Our TCC paper [Breaking the Edge: Enabling Efficient Neural Network Inference on Integrated Edge Devices](https://www.computer.org/csdl/journal/cc/2025/02/10959707/25LW8D6NirS) was recognized as both an **ESI Highly Cited Paper** and an **ESI Hot Paper**.
- 🎉 **2026.10:** Our paper on [compressed model-state management for heterogeneous LLM fine-tuning with FlagScale](https://statesys2026.hotcrp.com/doc/statesys2026-paper7.pdf) was accepted to **StateSys 2026**, a non-archival workshop co-located with ACM SIGOPS ATC 2026.
- 🎉 **2026.09:** Our demo paper [CEDAR: Compressed-Object Parallel Retrieval for Scalable AI Systems](https://doi.org/10.1145/3816891.3834853) was accepted to **ICPP 2026** and published in the workshop proceedings.
- 🇸🇬 **2026.03:** Started a visiting scholar appointment at National University of Singapore, working on low-bit KV cache quantization and hardware/software co-designed LLM inference optimization.
- 🎉 **2026.02:** Two papers were accepted to SIGMOD 2026, on efficient updates for rule-based compressed graphs and GPU-native learned lossless lightweight compression.

</div>

{% if site.blog_enabled %}
{% include blog-recent.html %}
{% endif %}

Publications
---

<div class="paper-box" id="pub-tetramla">
<div class="paper-box-image"><span class="badge">ASPLOS 2027</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">TetraMLA: A Runtime for Direct INT4 Multi-Head Latent Attention on Tensor Cores</p>

**Jiawei Guan**, Feng Zhang, Jiesong Liu, Xipeng Shen

<p class="pub-venue">ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), 2027. Accepted December 2026.</p>

</div>
</div>

<div class="paper-box" id="pub-mu-zero">
<div class="paper-box-image"><span class="badge">ICLR 2027</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">µ-ZERO: ZERO-ANCHORED LOG COMPANDING FOR KV CACHE QUANTIZATION</p>

**Jiawei Guan**, Feng Zhang, Jiesong Liu, Xipeng Shen

<p class="pub-venue">International Conference on Learning Representations (ICLR), 2027. Accepted December 2026.</p>

</div>
</div>

<div class="paper-box" id="pub-lossless-tensors">
<div class="paper-box-image"><span class="badge">Acta Electronica Sinica</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">Losslessly Compressed Tensor Representations and Storage System Optimization for Large Language Model Inference</p>

<strong>Jiawei Guan</strong><sup>1,2,3</sup>, Feng Zhang<sup>1,2,3*</sup>, Qingfeng Tang<sup>4</sup>, Xiaoyong Du

<p class="pub-venue">Acta Electronica Sinica. Accepted December 2026. * Corresponding author.</p>

</div>
</div>

<div class="paper-box" id="pub-memrift">
<div class="paper-box-image"><span class="badge">CGO 2027</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">MemRift: A Runtime for Efficient Lossless Compression in On-Device LLM Learning with Unified Memory</p>

**Jiawei Guan**, Feng Zhang, Jiesong Liu, Xipeng Shen

<p class="pub-venue">IEEE/ACM International Symposium on Code Generation and Optimization (CGO), 2027. Accepted November 2026.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">StateSys 2026</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://statesys2026.hotcrp.com/doc/statesys2026-paper7.pdf">Compressed Model-State Management for Heterogeneous LLM Fine-Tuning with FlagScale</a></p>

Yuchen Meng, Feng Zhang, **Jiawei Guan**, Youyang Xia, Lin Feng, Mengsi Lyu, Ruidi Zhu, Yonghua Lin, Tiezhu Gao

<p class="pub-venue">First Workshop on State Management in Modern Parallel and Distributed Systems (StateSys), 2026. Accepted for presentation; non-archival.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">ICPP Demo 2026</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://doi.org/10.1145/3816891.3834853">CEDAR: Compressed-Object Parallel Retrieval for Scalable AI Systems</a></p>

**Jiawei Guan**, Feng Zhang, Yancong Wang, Bingsheng He, Jidong Zhai, Xiaoyong Du

<p class="pub-venue">Workshop Proceedings of the 55th International Conference on Parallel Processing (ICPP Workshops '26), Demo Paper, pp. 129–132, 2026. Published September 27, 2026.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">SIGMOD 2026</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">Enabling Efficient Update on Rule-Based Compressed Graph</p>

Lin Feng, Feng Zhang, Zheng Chen, Yuxin Tang, **Jiawei Guan**, Xiaowei Zhu, Xiaoyong Du

<p class="pub-venue">ACM Conference on Management of Data (SIGMOD), 2026</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">SIGMOD 2026</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">L3: A GPU-Native Co-Designed Data Format for Learned Lossless Lightweight Compression</p>

Youyang Xia, Feng Zhang, Junda Pan, Yihao Liu, **Jiawei Guan**, Huanchen Zhang, Xiaoyong Du

<p class="pub-venue">ACM Conference on Management of Data (SIGMOD), 2026</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">ICML 2026</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title">Compressed Semantic Retrieval as External Memory for Scalable AI Systems</p>

**Jiawei Guan**, Yancong Wang, Feng Zhang, Qiang Yin, Wei Wang, Xiaoyong Du

<p class="pub-venue">ICML Workshop, 2026</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">VLDB 2025</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://dl.acm.org/doi/10.14778/3725688.3725689">A Systematic Study on Early Stop Metrics in HPO and the Implications of Uncertainty</a></p>

**Jiawei Guan**, Feng Zhang, Jiesong Liu, Xipeng Shen

<p class="pub-venue">International Conference on Very Large Data Bases (VLDB), 2025</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">VLDB 2025</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://dl.acm.org/doi/10.14778/3748191.3748204">Improving Time Series Data Compression in Apache IoTDB</a></p>

Yuxin Tang, Feng Zhang, **Jiawei Guan**, Yuan Tian, Xiangdong Huang, Chen Wang, Jianmin Wang, Xiaoyong Du

<p class="pub-venue">International Conference on Very Large Data Bases (VLDB), 2025</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">TCC 2025</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://www.computer.org/csdl/journal/cc/2025/02/10959707/25LW8D6NirS">Breaking the Edge: Enabling Efficient Neural Network Inference on Integrated Edge Devices</a></p>

Feng Zhang, Chenyang Zhang, **Jiawei Guan**, Qiangjun Zhou, Kuangyu Chen, Xiao Zhang, Bingsheng He, Jidong Zhai, Xiaoyong Du

<p class="pub-venue">TCC, 2025</p>

<p class="pub-recognition"><span class="pub-recognition-badge">ESI Highly Cited Paper</span><span class="pub-recognition-badge pub-recognition-badge--hot">ESI Hot Paper</span></p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">SIGMOD 2024</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://dl.acm.org/doi/abs/10.1145/3626765">Homomorphic Compression: Making Text Processing on Compression</a></p>

**Jiawei Guan**, Feng Zhang, Siqi Ma, Kuangyu Chen, Yihua Hu, Yuxing Chen, Anqun Pan, Xiaoyong Du

<p class="pub-venue">ACM Conference on Management of Data (SIGMOD), 2024. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">VLDB 2024</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://dl.acm.org/doi/10.14778/3665844.3665852">Improving Graph Compression for Efficient Resource-Constrained Graph Analytics</a></p>

Qian Xu, Juan Yang, Feng Zhang, Zheng Chen, **Jiawei Guan**, Kang Chen, Ju Fan, Youren Shen, Ke Yang, Yu Zhang, Xiaoyong Du

<p class="pub-venue">Proceedings of the VLDB Endowment (PVLDB), 2024. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">VLDB Demo 2024</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://guan-jw.github.io/files/p2088-guan.pdf">HocoPG: A Database System with Homomorphic Compression for Text Processing</a></p>

**Jiawei Guan**, Feng Zhang, Yuxin Tang, Weitang Ye, Xiaoyong Du

<p class="pub-venue">VLDB Demo Track, 2024. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">NeurIPS 2024</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="http://fred1031.github.io/files/NeurIPS2024.pdf">UQ-Guided Hyperparameter Optimization for Iterative Learners</a></p>

Jiesong Liu, Feng Zhang, **Jiawei Guan**, Xipeng Shen

<p class="pub-venue">Conference on Neural Information Processing Systems (NeurIPS), 2024. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">TC 2024</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="http://fred1031.github.io/files/TC2024.pdf">Enabling Efficient Deep Learning on MCU with Transient Redundancy Elimination</a></p>

Jiesong Liu, Feng Zhang, **Jiawei Guan**, Hsing-Hsuan Sung, Xiaoyong Du, Xipeng Shen

<p class="pub-venue">IEEE Transactions on Computers (TC), 2024. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">ASPLOS 2023</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://research.csc.ncsu.edu/picture/publications/papers/asplos23a_mcu.pdf">Space-Efficient TREC for Enabling Deep Learning on Microcontrollers</a></p>

Jiesong Liu, Feng Zhang, **Jiawei Guan**, Hsin-Hsuan Sung, Xiaoguang Guo, Xiaoyong Du, Xipeng Shen

<p class="pub-venue">Architectural Support for Programming Languages and Operating Systems (ASPLOS), 2023. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">SIGMOD 2023</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://research.csc.ncsu.edu/picture/publications/papers/sigmod23.pdf">CompressGraph: Efficient Parallel Graph Analytics with Rule-Based Compression</a></p>

Zheng Chen, Feng Zhang, **Jiawei Guan**, Jidong Zhai, Xipeng Shen, Huanchen Zhang, Wentong Shu, Xiaoyong Du

<p class="pub-venue">ACM Conference on Management of Data (SIGMOD), 2023. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">TKDE 2023</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10106424">Expanding the Edge: Enabling Efficient Winograd CNN Inference With Deep Reuse on Edge Device</a></p>

Feng Zhang, Ruofan Wu, **Jiawei Guan**, Zhen Zheng, Xiaoguang Guo, Xiao Zhang, Xiaoyong Du, Xipeng Shen

<p class="pub-venue">IEEE Transactions on Knowledge and Data Engineering (TKDE), 2023. CCF A.</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">NeurIPS 2022</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://proceedings.neurips.cc/paper_files/paper/2022/file/a995960dd0193654d6b18eca4ac5b936-Paper-Conference.pdf">TREC: Transient Redundancy Elimination-based Convolution</a></p>

**Jiawei Guan**, Feng Zhang, Jiesong Liu, Hsin-Hsuan Sung, Ruofan Wu, Xiaoyong Du, Xipeng Shen

<p class="pub-venue">Conference on Neural Information Processing Systems (NeurIPS), 2022. CCF A. Acceptance rate: 25.6% (2,672/10,411).</p>

</div>
</div>

<div class="paper-box">
<div class="paper-box-image"><span class="badge">WWW 2022</span></div>
<div class="paper-box-text" markdown="1">

<p class="pub-title"><a href="https://research.csc.ncsu.edu/picture/publications/papers/www2022.pdf">DREW: Efficient Winograd CNN Inference with Deep Reuse</a></p>

Ruofan Wu, Feng Zhang, **Jiawei Guan**, Zhen Zheng, Xiaoyong Du, Xipeng Shen

<p class="pub-venue">The Web Conference (WWW), 2022. CCF A. Acceptance rate: 17.7% (323/1,822).</p>

</div>
</div>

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
