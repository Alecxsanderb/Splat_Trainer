# HUMAN-WRITTEN (core) — see CLAUDE.md. Do not AI-generate content in this file.

# This is the last thing I needed to have a full replica of the original 3DGS
# implementation. Unfortunately I misjudged the amount of work this project would take
# and was not able to get to this despite my best efforts. 

# In essence, densification is the process of merging, splitting, and pruning
# Gaussians according to certain criteria, with the goal of maintaining high levels of
# detail while preventing unnecessary or obsolete Gaussians. The original implementaiton
# from INRA 2023 had a schedule that would do this according to Gaussian size, opacity,
# and proximity every couple hundred iterations. The Taming 3DGS paper by Kerbl et al.
# improved upon this by using accumulated loss to further inform the process; encouraging
# more densely-packed Gaussians in areas with high levels of detail, and lower densities
# in simpler areas. I would have liked to replicate their algorithm, since it's built
# upon the first and doesn't seem much more complicated. 

# I say more complicated because densification is the trickiest part of the process,
# since the Adam state needs to be maintained throughout. I honestly don't know how
# I would do that, but I didn't have the time anyway. 