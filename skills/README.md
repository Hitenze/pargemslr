# Skills for AI agents

Instructions for coding agents that use ParGeMSLR, in the [Agent Skills](https://agentskills.io)
format.

| Skill | For |
|---|---|
| [`use-pargemslr`](use-pargemslr/SKILL.md) | Build the library, solve a matrix with the drivers, call it from C++, C, hypre, MFEM or PETSc |
| [`tune-pargemslr`](tune-pargemslr/SKILL.md) | Choose the options, and what to do when the solver is slow or does not converge |

There is one copy of each skill. `.claude/skills` (Claude Code) and `.agents/skills` (Codex and
other agents) have symbolic links to it, so an agent that works in this repository finds them by
itself. Git on Windows may check the links out as text files. Then copy the two folders above to
the place where your agent looks for skills.

To use a skill in your own project, copy its folder there too. The skills point to the
documentation in this repository, so keep a clone of it at hand.
