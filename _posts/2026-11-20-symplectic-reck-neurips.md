---
layout: post
title: "Symplectic Reck: Physical Learning of Squeezing Operations"
date: 2026-11-20 12:00:00 +0000
categories: research
tags: ["physics", "physical learning", "math"]
---

Happy to share our [paper](https://arxiv.org/abs/2611.10206) and [code](https://github.com/janetzhong/symplectic-reck) on Symplectic Reck: In-Situ Learning of Gaussian Quantum Operations, to be presented at the NeurIPS 2026 main track! It's about a physical learning algorithm with squeezed light.

**Physical learning** means running the algorithm on the hardware itself. You measure the system, use the measurement to calculate the next setting, and set the hardware from that feedback. Because it learns through the real device, it can compensate for some hardware imperfections, like calibration errors. In photonics, one form of physical learning is called [self-configuring optics (Miller, 2013)](https://doi.org/10.1364/PRJ.1.000001).

**Squeezed light.** In classical physics, we can know the position and momentum of something precisely, which I represent as a dot below. For light, the analogous variables are the two field quadratures $$x$$ and $$p$$. In the quantum case, we can't know these perfectly because of the uncertainty principle, so instead we have an uncertainty blob (the coherent state below). Even at zero amplitude (the vacuum), there's still an uncertainty blob. We can't get rid of this fundamental uncertainty, but we can squeeze it, so that it's smaller in one quadrature and larger in the other. Squeezed light has promising applications in quantum sensing, and has most famously been used in gravitational-wave detection. Gaussian light is when the uncertainty blob is Gaussian, which is a bit simpler to study, and that's the case we focus on in this work.

<img src="/assets/symplectic_reck/phase_space.png" alt="Phase space: classical dot, coherent state, vacuum, squeezed vacuum" style="width: 100%; height: auto;">

**Unitary Reck.** In optics, physical learning has mostly been demonstrated with classical light. There, a common architecture is the [Reck mesh (Reck et al., 1994)](https://doi.org/10.1103/PhysRevLett.73.58): a triangular array of small two-mode blocks made of beam splitters and phase shifters. Meshes like this have been used as the base for [optical neural networks (Shen et al., 2017)](https://www.nature.com/articles/nphoton.2017.93). On the physical learning side, they were recently used to [separate partially coherent light into its mutually incoherent components (Mor et al., 2026)](https://www.nature.com/articles/s41566-026-02035-6). They have also been used to unscramble unknown unitary mode mixing ([Annoni et al., 2017](https://doi.org/10.1038/lsa.2017.110), [Milanizadeh et al., 2022](https://doi.org/10.1038/s41377-022-00884-8)), which is essentially the classical-optics analogue of our task. The in-situ inverse of an unknown unitary $$U_{\mathrm{unk}}$$ is shown below. $$U_{\mathrm{unk}}$$ mixes the modes with beam splitters and phase shifters, and the Reck mesh learns to invert it one block at a time, bringing the combined system to the identity.

<img src="/assets/symplectic_reck/unitary_reck_nulling.gif" alt="Unitary Reck mesh undoing an unknown unitary one gate at a time" style="width: 100%; height: auto;">

**Symplectic Reck.** Can we do the same unscrambling with squeezing operations? Since the triangular array works with classical light, we conjectured that the analogous triangular array, with squeezers added to the blocks, would also work. Squeezers together with beam splitters and phase shifters give symplectic transforms, so we call this the symplectic Reck mesh. In the paper we prove that it works for generic symplectic transforms. Below, $$S_{\mathrm{unk}}$$ is an unknown multimode squeezing operation, and the mesh inverts it one block at a time, so the combined system again becomes the identity.

<img src="/assets/symplectic_reck/symplectic_reck_nulling.gif" alt="Symplectic Reck mesh undoing an unknown symplectic transform one block at a time" style="width: 100%; height: auto;">

**Why learn it in situ?** The usual approach is to measure the unknown transform (tomography), compute its inverse offline, and compile that into gate settings. The problem is that compiling relies on a model of what each gate setting actually does in the hardware, and that model is never perfect, for example because of fabrication imperfections or thermal crosstalk between components. Once the gates are programmed, these calibration errors stay. In situ, each gate is set from the measured response of the actual mesh, so the learned settings can account for these calibration errors. The plot below shows this in simulation. It's the tomography error minus the in-situ error, so above zero means in situ does better, which happens once the calibration errors outweigh the measurement noise. For more implementation details, see the [paper](https://arxiv.org/abs/2611.10206) or [code](https://github.com/janetzhong/symplectic-reck).

<p style="margin-bottom: 6px; text-align: center;">Conventional approach</p>
<div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px; margin-bottom: 15px;">
<span style="border: 1px solid #aaa; background: #f2f2f2; color: #111; border-radius: 6px; padding: 4px 12px;">measure <i>S</i><sub>unk</sub></span> &rarr;
<span style="border: 1px solid #aaa; background: #f2f2f2; color: #111; border-radius: 6px; padding: 4px 12px;">compute inverse</span> &rarr;
<span style="border: 1px solid #aaa; background: #f2f2f2; color: #111; border-radius: 6px; padding: 4px 12px;">compile to gates</span> &rarr;
<span style="border: 1px solid #aaa; background: #f2f2f2; color: #111; border-radius: 6px; padding: 4px 12px;">program once</span>
</div>

<p style="margin-bottom: 6px; text-align: center;">In situ (physical learning)</p>
<div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px; margin-bottom: 15px;">
<span style="border: 1px solid #1d4ed8; background: #e5edfb; color: #111; border-radius: 6px; padding: 4px 12px;">measure a local response through the real gates</span> &#8644;
<span style="border: 1px solid #1d4ed8; background: #e5edfb; color: #111; border-radius: 6px; padding: 4px 12px;">set the gates</span>
</div>

<img src="/assets/symplectic_reck/insitu_minus_tomography.png" alt="Simulated tomography error minus in-situ error vs gate-parameter error; above zero means in situ does better" style="width: 65%; height: auto; display: block; margin: 0 auto;">

**What's next?** One of the main challenges for an experimental hardware demonstration is likely loss, since our theory assumes lossless operations, so extensions that mitigate or account for loss would be useful. Learning inverses in situ is also just one physical learning algorithm, and extensions to other algorithms, or to architectures beyond triangular factorizations, would be useful too. These may bring new applications in continuous-variable quantum information.

Thanks to my co-authors and the Toyota Research Institute of North America for this work!
