---
icon: lucide/home
---

# Raytrax: ECRH ray tracing in JAX

Raytrax is a Python library for the simulation of Electron Cyclotron Resonance Heating (ECRH) of fusion plasmas. Based on [JAX](https://docs.jax.dev), it features fast computation due to just-in-time (JIT) compilation and allows for automated differentation of its result, making it particularly suited for parameter optimization in fusion power plant design.

Raytrax employs the geometric optics (or WKB) approximation for microwave rays. It solves the ray tracing equations for a cold plasma Hamiltonian and computes the absorption coefficient along the ray with the fully relativistic dielectric tensor, following the approach of Travis[^1]. The method and a validation against Travis for W7-X are described in the paper[^2].

Raytrax is released under the MIT License. If you use Raytrax in your research, please cite the paper.

!!! info

    See [limitations](limitations.md) for a list of current limitations.


[^1]: Marushchenko, Nikolai B., Yu Turkin, and Henning Maaßberg. "Ray-tracing code TRAVIS for ECR heating, EC current drive and ECE diagnostic." Computer Physics Communications 185.1 (2014): 165-176. [doi:10.1016/j.cpc.2013.09.002](https://doi.org/10.1016/j.cpc.2013.09.002)
[^2]: Straub, David M., Pavel Aleynikov, Nikolai Marushchenko, and Philipp Jurašić. "Raytrax: A Python Package for ECRH Ray Tracing Based on JAX." arXiv:2612.26254 (2026). [doi:10.48550/arXiv.2612.26254](https://doi.org/10.48550/arXiv.2612.26254)



---

[![](https://upload.wikimedia.org/wikipedia/commons/d/d3/Logo_Proxima_Fusion.svg){ width="200" align="left" }](https://www.proximafusion.com)

[![](https://upload.wikimedia.org/wikipedia/de/1/1e/Hochschule_f%C3%BCr_angewandte_Wissenschaften_M%C3%BCnchen_logo.svg){width="150" align="right"}](https://www.hm.edu)

<div style="clear:both"></div>