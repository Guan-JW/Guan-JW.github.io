---
layout: academic
title: "Publications"
permalink: /publications/
author_profile: false
---

<div class="publications-intro">
<h1>Publications</h1>
<p>The full list, organized by year. <a href="{{ site.author.googlescholar }}">Google Scholar <span aria-hidden="true">↗</span></a></p>
</div>

{% assign sorted_papers = site.data.publications | sort: 'year' | reverse %}
{% assign publication_years = sorted_papers | group_by: 'year' %}
<nav class="year-index" aria-label="Publication years">
{% for group in publication_years %}<a href="#year-{{ group.name }}">{{ group.name }}</a>{% endfor %}
</nav>

{% for group in publication_years %}
<section aria-labelledby="year-{{ group.name }}" class="publication-year">
<h2 id="year-{{ group.name }}">{{ group.name }}</h2>
{% assign papers_for_year = site.data.publications | where: 'year', group.items[0].year %}
{% for paper in papers_for_year %}{% include academic-paper.html paper=paper %}{% endfor %}
</section>
{% endfor %}
