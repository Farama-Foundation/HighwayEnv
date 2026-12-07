# Release Notes

## v1.12.2: Bug fixes, documentation improvements and experimental random road environment

*Released on 2026-12-01 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.12.2) - [PyPI](https://pypi.org/project/highway-env/v1.12.2/)*

<h1>HighwayEnv v1.12.2</h1>
<p>This is a bugfix release which also brings documentation improvements and an experimental environment.</p>
<h2>Experimental (<strong>unstable</strong>)</h2>
<ul>
<li>A new <code>random-road</code> environment which features procedural generation of road network by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/JosephParayil/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/JosephParayil">@JosephParayil</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4887387814" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/715" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/715/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/715">#715</a>)</li>
</ul>
<h2>Bug fix</h2>
<ul>
<li>Fixed an unexpected crash when initializing <code>LidarObservation</code> with specific number of cells by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/DenisDrobyshev/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/DenisDrobyshev">@DenisDrobyshev</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5185078613" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/734" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/734/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/734">#734</a>)</li>
<li>Treat <code>count=0</code> as zero neighbours in <code>Road.close_objects_to</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/yurekami/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/yurekami">@yurekami</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5336095624" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/739" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/739/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/739">#739</a>)</li>
<li>Pass <code>speed_range</code> from <code>DiscreteAction</code> to <code>ContinuousAction</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mottopanikeiku/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mottopanikeiku">@mottopanikeiku</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5888057264" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/753" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/753/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/753">#753</a>)</li>
<li>Reject non-finite continuous actions with a clear error by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/blessedefe4real/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/blessedefe4real">@blessedefe4real</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6453156526" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/765" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/765/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/765">#765</a>)</li>
<li>Raise <code>ValueError</code> when initializing <code>LinearSpline2D</code> with invalid length by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6708135940" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/770" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/770/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/770">#770</a>)</li>
</ul>
<h2>Documentation</h2>
<ul>
<li>Replace <code>u-turn</code> environment's GIF with an episode recorded by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/sean-from-japan/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/sean-from-japan">@sean-from-japan</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5631517989" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/746" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/746/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/746">#746</a>)</li>
<li>List all environments in the quickstart by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/NearCai/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/NearCai">@NearCai</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5901248886" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/754" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/754/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/754">#754</a>)</li>
<li>Fix incorrect configuration key for collision reward in documentation by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/NearCai/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/NearCai">@NearCai</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5908668848" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/755" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/755/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/755">#755</a>)</li>
<li>Icon &amp; UI improvement for documentation website by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/BolunDai0216/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/BolunDai0216">@BolunDai0216</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jyotirmaypaliwal/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jyotirmaypaliwal">@jyotirmaypaliwal</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6535402487" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/766" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/766/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/766">#766</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6538823501" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/767" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/767/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/767">#767</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6694426240" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/768" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/768/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/768">#768</a>)</li>
</ul>
<h2>New Contributors</h2>
<ul>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/DenisDrobyshev/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/DenisDrobyshev">@DenisDrobyshev</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5185078613" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/734" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/734/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/734">#734</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/JosephParayil/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/JosephParayil">@JosephParayil</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4887387814" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/715" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/715/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/715">#715</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/yurekami/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/yurekami">@yurekami</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5336095624" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/739" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/739/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/739">#739</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/sean-from-japan/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/sean-from-japan">@sean-from-japan</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5631517989" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/746" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/746/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/746">#746</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/NearCai/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/NearCai">@NearCai</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5901248886" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/754" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/754/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/754">#754</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mottopanikeiku/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mottopanikeiku">@mottopanikeiku</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="5888057264" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/753" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/753/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/753">#753</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/jyotirmaypaliwal/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/jyotirmaypaliwal">@jyotirmaypaliwal</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6538823501" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/767" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/767/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/767">#767</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/blessedefe4real/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/blessedefe4real">@blessedefe4real</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="6453156526" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/765" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/765/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/765">#765</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/HighwayEnv/compare/v1.12.1...v1.12.2"><tt>v1.12.1...v1.12.2</tt></a></p>

## v1.12.1: Bug fixes regarding intersection env & enhancements regarding community contributions

*Released on 2026-08-07 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.12.1) - [PyPI](https://pypi.org/project/highway-env/v1.12.1/)*

<h1>HighwayEnv v1.12.1</h1>
<p>This is a minor bug fix + maintenance release, mainly affecting the <code>intersection</code> environment and its variants.</p>
<h2>Bug fix</h2>
<ul>
<li>Prevent in-loop list mutation &amp; removing controlled vehicles in rare cases by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/AntaresFeng/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/AntaresFeng">@AntaresFeng</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4968453623" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/721" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/721/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/721">#721</a>)</li>
<li>Validate nested config dicts in <code>default_config</code> override for all envs &amp; fix default config for variants of <code>intersection</code> env by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/AntaresFeng/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/AntaresFeng">@AntaresFeng</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4998104410" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/724" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/724/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/724">#724</a>)</li>
<li>Prevent <code>uint8</code> overflow of <code>OccupancyGrid</code> observation shape by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/teddytennant/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/teddytennant">@teddytennant</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4839698019" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/709" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/709/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/709">#709</a>)</li>
</ul>
<h2>Documentation</h2>
<ul>
<li>Fixed documentation website's edit button by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4823117439" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/708" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/708/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/708">#708</a>)</li>
<li>Use the new <code>celshast</code> package for documentation theme by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4921243760" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/719" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/719/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/719">#719</a>)</li>
</ul>
<h2>Community</h2>
<ul>
<li>Initial version of our AI policy for contribution by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4874897001" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/714" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/714/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/714">#714</a>)</li>
<li>Ensure the appropriate line ending is enforced w/ <code>.gitattributes</code> &amp; pre-commit by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4919244084" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/717" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/717/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/717">#717</a>)</li>
</ul>
<h2>CI and build</h2>
<ul>
<li>Update license and use PEP 639 license declaration in <code>pyproject.toml</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4920421520" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/718" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/718/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/718">#718</a>)</li>
<li>Extend CI to cover macOS &amp; Windows by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4998362141" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/725" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/725/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/725">#725</a>)</li>
<li>General CI improvements by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mwydmuch/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mwydmuch">@mwydmuch</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4864295272" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/710" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/710/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/710">#710</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4864312561" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/712" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/712/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/712">#712</a>)</li>
</ul>
<h2>Others</h2>
<ul>
<li>Specify docstring convention for HighwayEnv to be <code>pep257</code> &amp; minor linting improvements by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4970622029" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/722" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/722/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/722">#722</a>)</li>
</ul>
<h2>New Contributors</h2>
<ul>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/teddytennant/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/teddytennant">@teddytennant</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4839698019" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/709" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/709/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/709">#709</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/AntaresFeng/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/AntaresFeng">@AntaresFeng</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4968453623" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/721" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/721/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/721">#721</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/HighwayEnv/compare/v1.12...v1.12.1"><tt>v1.12...v1.12.1</tt></a></p>

## v1.12: Vehicle behaviour fix, generic merge env, Gymnasium-compliant render behaviour, and docs refresh

*Released on 2026-07-06 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.12) - [PyPI](https://pypi.org/project/highway-env/v1.12/)*

<h1>HighwayEnv v1.12.0</h1>
<p>This is a big release that brings:</p>
<ul>
<li>a new generic version of the <code>merge</code> environment</li>
<li>major documentation updates</li>
<li>reduction in startup latency</li>
<li>improvements in dependency situation (replacing <code>pygame</code> with <code>pygame-ce</code>, removing <code>scipy</code>)</li>
<li>multiple new environment versions due to a bug discovered in neighbouring vehicle detection in environments with multiple road segments (causing non-player vehicles to have a higher likelihood of crashing than they should, as shown <a href="https://highway-env.farama.org/main/dynamics/road/neighbour_vehicles/" rel="nofollow">here</a>).</li>
</ul>
<h2>Minor breaking change</h2>
<p>Previously, HighwayEnv did not implement render mode <a href="https://gymnasium.farama.org/main/api/env/#gymnasium.Env.render" rel="nofollow">according to Gymnasium</a>; instead, whether the environments are actually rendered is set with the <code>offscreen_rendering</code> config key. <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4807051110" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/700" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/700/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/700">#700</a> introduced correct behaviour for treating different values of <code>render_mode</code>, while still keeping old config keys as overrides:</p>
<ul>
<li><code>render_mode="human"</code> -&gt; render to window by default, <code>render()</code> returns <code>None</code></li>
<li><code>render_mode="rgb_array"</code> -&gt; headless render by default, <code>render()</code> returns image array</li>
<li>Keeping <code>offscreen_rendering</code> in config as an override</li>
<li>The <code>OFFSCREEN_RENDERING</code> environment variable is now <strong>ignored</strong> because <a href="https://peps.python.org/pep-0020/#the-zen-of-python" rel="nofollow">explicit is better than implicit</a></li>
</ul>
<p>So, basically, you can set <code>render_mode="rgb_array"</code> and pass <code>offscreen_rendering=True</code> in the config dict to get both an RGB array returned by <code>render()</code> and pygame rendering in a new window for your viewing pleasure (note that you still need <code>real_time_rendering=True</code> to render at the intended fps).</p>
<h2>New environment variant</h2>
<ul>
<li>Generic version of the <code>merge</code> environment (<code>merge-generic-v0</code>, <code>merge-generic-v1</code>) by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Minipoloalex/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Minipoloalex">@Minipoloalex</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4767936923" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/694" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/694/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/694">#694</a>)</li>
</ul>
<h2>New environment version</h2>
<ul>
<li>With neighbour vehicle detection fix: <code>exit-v1</code>, <code>intersection-v2</code>, <code>intersection-multi-agent-v2</code>, <code>merge-v1</code>, <code>racetrack-v1</code>, <code>racetrack-large-v1</code>, <code>racetrack-oval-v1</code>, <code>roundabout-v1</code>, <code>roundabout-generic-v1</code>, <code>u-turn-v1</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Lidang-Jiang/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Lidang-Jiang">@Lidang-Jiang</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4206169441" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/667" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/667/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/667">#667</a>)</li>
</ul>
<h2>Bug fix</h2>
<ul>
<li>Fix <code>neighbour_vehicles</code> not detecting vehicles on connected lanes by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Lidang-Jiang/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Lidang-Jiang">@Lidang-Jiang</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4206169441" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/667" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/667/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/667">#667</a>)</li>
<li>Ensure compliance with Gymnasium's definition of <code>render_mode</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4807051110" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/700" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/700/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/700">#700</a>)</li>
<li>Minor typing and NumPy 2.x compatibility fixes by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4804024853" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/698" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/698/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/698">#698</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4821330839" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/705" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/705/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/705">#705</a>)</li>
<li>Call <code>super</code> in <code>LinearVehicle.randomize_behavior</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/m-walters/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/m-walters">@m-walters</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="2470947623" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/614" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/614/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/614">#614</a>)</li>
</ul>
<h2>Dependencies</h2>
<ul>
<li>Replaced <code>pygame</code> with <code>pygame-ce</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4693498615" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/678" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/678/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/678">#678</a>)</li>
<li>Removed dependency on <code>scipy</code> by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4729286180" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/691" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/691/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/691">#691</a>)</li>
</ul>
<h2>Performance</h2>
<ul>
<li>Reduced startup latency by initializing only the needed <code>pygame</code> modules by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4708524486" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/687" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/687/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/687">#687</a>)</li>
</ul>
<h2>Documentation</h2>
<ul>
<li>Docs added for 4 existing environments (<code>exit</code>, <code>lane_keeping</code>, <code>two_way</code>, <code>u_turn</code>) by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4803976437" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/697" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/697/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/697">#697</a>)</li>
<li>Docs added for rendering modes and configurations by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4807051110" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/700" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/700/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/700">#700</a>)</li>
<li>Docs added for neighbour vehicle detection issue by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Lidang-Jiang/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Lidang-Jiang">@Lidang-Jiang</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4206169441" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/667" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/667/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/667">#667</a>)</li>
<li>Release notes section by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4821576030" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/706" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/706/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/706">#706</a>)</li>
<li>Update outdated sections in docs by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4805874378" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/699" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/699/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/699">#699</a>)</li>
<li>Fixed warnings in documentation build process by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Luzijano/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Luzijano">@Luzijano</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4720824316" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/690" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/690/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/690">#690</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4771973925" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/695" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/695/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/695">#695</a>)</li>
</ul>
<h2>Community</h2>
<ul>
<li>Readme rewritten for compactness by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/kydrahul/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/kydrahul">@kydrahul</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4700966965" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/682" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/682/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/682">#682</a>)</li>
<li>Contributing guideline written by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/kydrahul/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/kydrahul">@kydrahul</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4809475164" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/702" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/702/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/702">#702</a>)</li>
<li>Issue &amp; pull request templates by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4694823062" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/679" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/679/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/679">#679</a>)</li>
<li>Unit test coverage requirements for pull requests by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4821330839" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/705" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/705/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/705">#705</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4822044895" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/707" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/707/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/707">#707</a>)</li>
</ul>
<h2>CI and build</h2>
<ul>
<li>General CI improvements by <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mwydmuch/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mwydmuch">@mwydmuch</a> &amp; <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> (<a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4695286755" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/680" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/680/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/680">#680</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4695361354" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/681" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/681/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/681">#681</a>, <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4701311862" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/683" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/683/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/683">#683</a>)</li>
</ul>
<h2>New Contributors</h2>
<ul>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Trenza1ore/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Trenza1ore">@Trenza1ore</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4693498615" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/678" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/678/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/678">#678</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/mwydmuch/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/mwydmuch">@mwydmuch</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4695286755" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/680" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/680/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/680">#680</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/kydrahul/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/kydrahul">@kydrahul</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4700966965" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/682" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/682/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/682">#682</a></li>
<li><a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/Luzijano/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/Luzijano">@Luzijano</a> made their first contribution in <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="4720824316" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/690" data-hovercard-type="pull_request" data-hovercard-url="/Farama-Foundation/HighwayEnv/pull/690/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/pull/690">#690</a></li>
</ul>
<p><strong>Full Changelog</strong>: <a class="commit-link" href="https://github.com/Farama-Foundation/HighwayEnv/compare/v1.11...v1.12"><tt>v1.11...v1.12</tt></a></p>

## v1.11: Python 3.14 support, new env variant, and stability updates

*Released on 2026-05-10 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.11) - [PyPI](https://pypi.org/project/highway-env/v1.11/)*

<h2>Changes since <code>v1.10.2</code></h2>
<h3>Compatibility</h3>
<ul>
<li>Added Python 3.14 support.</li>
<li>Dropped Python 3.9 support.</li>
<li>Fixed NumPy 2.0 compatibility.</li>
<li>Modernized build configuration.</li>
</ul>
<h3>CI and build tooling</h3>
<ul>
<li>Added CI/install support for <code>pygame</code> system dependencies.</li>
<li>Installed SDL2/freetype/portmidi packages for docs/build environment.</li>
</ul>
<h3>Bug fixes</h3>
<ul>
<li>Fixed <code>SubprocVecEnv</code> <code>ConnectionResetError</code> with <code>forkserver/spawn</code>.</li>
<li>Fixed zero division in <code>LinearSpline2D</code>.</li>
<li>Fixed divide-by-zero warning in <code>LidarObservation</code>.</li>
<li>Fixed incorrect coordinate transformation in spline.</li>
</ul>
<h3>Features and docs</h3>
<ul>
<li>Added a generic version of the roundabout environment.</li>
<li>Refreshed docs branding and added <code>mise</code>/<code>just</code> tooling.</li>
<li>Updated docs workflows and README content.</li>
<li>Added multiple paper citations / references.</li>
</ul>

## v1.10.2: Bug fixes and new env

*Released on 2025-10-18 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.10.2) - [PyPI](https://pypi.org/project/highway-env/v1.10.2/)*

<ul>
<li>Adds racetrack-oval-v0</li>
<li>Minor fixes</li>
</ul>

## v1.10.1: Gymasium v1.0 support

*Released on 2024-08-19 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.10.1) - [PyPI](https://pypi.org/project/highway-env/v1.10.1/)*

<p>Fix release workflow</p>

## v1.10: Gymnasium v1.0 support

*Released on 2024-08-18 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.10) - [PyPI](https://pypi.org/project/highway-env/v1.10/)*

<p>Update to support Gymnasium v1.0</p>

## v1.9.1: Update release version

*Released on 2024-08-11 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.9.1) - [PyPI](https://pypi.org/project/highway-env/v1.9.1/)*

<p>(Didn't see that the version definition had been moved from config to <strong>init</strong>)</p>

## v1.9: Bug fixes

*Released on 2024-08-11 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.9) - [PyPI](https://pypi.org/project/highway-env/v1.9/)*

<ul>
<li>Fix creation of vehicles in parking env</li>
<li>Bug fixes for kinematics observation</li>
<li>Fix Lidar observation</li>
<li>Fix boundaries check in occupancy grid observation</li>
<li>Update docs</li>
<li>Update numpy deprecated calls</li>
<li>Fix road priorities</li>
<li>Fix non-determinism in route planning</li>
<li>Fix multiagent wrapper for intersection env</li>
</ul>

## v1.8.2: Hotfix of parking env reward function

*Released on 2023-05-30 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.8.2) - [PyPI](https://pypi.org/project/highway-env/v1.8.2/)*

<ul>
<li>Fix collision reward in parking env</li>
<li>Minor update of documentation and workflows</li>
<li>Minor update of example notebooks</li>
<li>Update rendering logic</li>
</ul>

## v1.8.1: Hotfix of env registration entrypoint with gymnasium

*Released on 2023-03-22 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.8.1) - [PyPI](https://pypi.org/project/highway-env/v1.8.1/)*

## v1.8: Move from gym to gymnasium

*Released on 2023-03-18 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.8) - [PyPI](https://pypi.org/project/highway-env/v1.8/)*

<ul>
<li>fix vehicle order in occupancy grid obs</li>
<li>fix broken seeding implementation</li>
<li>support numpy types for discrete actions</li>
<li>use Runge-Kutta 4 integration for dynamical continuous actions, making the dynamics make more stable</li>
<li>use gymnasium rather than gym</li>
</ul>

## v1.7.1: Hotfix of parking env init

*Released on 2022-12-19 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.7.1) - [PyPI](https://pypi.org/project/highway-env/v1.7.1/)*

<p>Fixes <a class="issue-link js-issue-link" data-error-text="Failed to load title" data-id="1502802209" data-permission-text="Title is private" data-url="https://github.com/Farama-Foundation/HighwayEnv/issues/400" data-hovercard-type="issue" data-hovercard-url="/Farama-Foundation/HighwayEnv/issues/400/hovercard" href="https://github.com/Farama-Foundation/HighwayEnv/issues/400">#400</a></p>

## v1.7: Add support for gym 0.26

*Released on 2022-11-06 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.7) - [PyPI](https://pypi.org/project/highway-env/v1.7/)*

<ul>
<li>Change the step / reset / render interfaces to match the new API of gym 0.26</li>
<li>Drop support for gym &lt;0.26</li>
</ul>

## v1.6: Environment variants with continuous actions and multi-objective, bug fixes.

*Released on 2022-08-14 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.6) - [PyPI](https://pypi.org/project/highway-env/v1.6/)*

<ul>
<li>fix a bug in generating discrete actions from continuous actions</li>
<li>fix more bugs related to changes in gym's latest versions</li>
<li>new intersection-env variant with continuous actions</li>
<li>add longitudinal/lateral/angular offsets to the lane as part of the kinematics observation's features</li>
<li>add more configurable options for reward function and termination conditions</li>
<li>add configurable min/max speed for continuous actions</li>
<li>bug fix for reward computation in the multi-agent setting</li>
<li>add get_available_actions for MultiAgentAction</li>
<li>fix various deprecation warnings</li>
<li>add a multi-objective version of HighwayEnv</li>
</ul>
<p>Huge thanks to contributors <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/zerongxi/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/zerongxi">@zerongxi</a>, <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/TibiGG/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/TibiGG">@TibiGG</a>, <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/KexianShen/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/KexianShen">@KexianShen</a>, <a class="user-mention notranslate" data-hovercard-type="user" data-hovercard-url="/users/lorandcheng/hovercard" data-octo-click="hovercard-link-click" data-octo-dimensions="link_type:self" href="https://github.com/lorandcheng">@lorandcheng</a></p>

## v1.5: New observation types and lane geometries, and bug fixes

*Released on 2022-03-19 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.5) - [PyPI](https://pypi.org/project/highway-env/v1.5/)*

<ul>
<li>Add documentation on continuous actions</li>
<li>Fix various bugs or imprecision in collision checks and obstacles rendering</li>
<li>Image observations are now centered on the observer vehicle</li>
<li>Fix the lane change behaviour in some situations</li>
<li>Add <code>TupleObservation</code>, which is a union of several observation types</li>
<li>Improve the accuracy of the <code>LidarObservation</code></li>
<li>Add support for <code>PolyLane</code>, and methods to save/load road networks from a config</li>
<li>Fix steering wheel / angle conversion</li>
<li>Change of the velocity term projection in the reward function</li>
<li>Add support for latest gym versions (&gt;=0.22) which dropped the Monitor wrapper</li>
<li>Add a copy of the <code>GoalEnv</code> interface which was removed from gym</li>
</ul>

## v1.4: New continuous control environment: racetrack-v0

*Released on 2021-09-21 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.4) - [PyPI](https://pypi.org/project/highway-env/v1.4/)*

<p>This release introduces additional content:</p>
<ul>
<li>a new continuous control environment, <code>racetrack-v0</code>, where the agent must learn to steer and follow the tracks, while avoiding other vehicles</li>
<li>a new <code>"on_road"</code> layer in the <code>OccupancyGrid</code> observation type, which enables the observer to see the drivable space</li>
<li>a new <code>"align_to_vehicle_axes"</code> option in the <code>OccupancyGrid</code> observation type, which renders the observation in the local vehicle frame</li>
<li>a new <code>DiscreteAction</code> action type, which discretizes the original <code>ContinuousAction</code> type. This allows to do low-level control, but with a small discrete action space (e.g. for DQN). Note that this is different from the <code>DiscreteMetaAction</code> type, which implements its own low-level sub-policies.</li>
<li>new example scripts and notebooks for training agents, such as a PPO continuous control policy for racetrack-v0.</li>
<li>updated documentation</li>
</ul>

## v1.3: Faster variant of highway-v0, and bug fixes

*Released on 2021-08-30 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.3) - [PyPI](https://pypi.org/project/highway-env/v1.3/)*

<p>This release contains</p>
<ul>
<li>A few fixes for compatibility with SB3</li>
<li>Some changes for video rendering and framerate</li>
<li><code>highway-fast-v0</code>: a faster variant of highway-v0 to train/debug models more quickly</li>
</ul>

## v1.2: Compatibility with stable-baselines3

*Released on 2021-04-29 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.2) - [PyPI](https://pypi.org/project/highway-env/v1.2/)*

<p>Minor update with</p>
<ul>
<li>different handling of image observations + example script with stable baselines</li>
<li>small changes in the dynamical model</li>
</ul>

## v1.1: First PyPI release

*Released on 2021-03-12 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.1) - [PyPI](https://pypi.org/project/highway-env/v1.1/)*

<p>Main changes:</p>
<ul>
<li>vehicles appearance</li>
<li>exit environment</li>
<li>u-turn environment</li>
<li>lidar observation</li>
<li>big fix in video recording</li>
</ul>

## v1.0: First stable release

*Released on 2020-09-07 - [GitHub](https://github.com/Farama-Foundation/HighwayEnv/releases/tag/v1.0) - [PyPI](https://pypi.org/project/highway-env/v1.0/)*
