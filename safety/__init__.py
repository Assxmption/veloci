"""
safety/ — small, dependency-free helpers for handling untrusted input.

Re-engineered (not copied) from the ideas in a reviewed third-party scraper
toolkit: validate URLs before fetching them, never log secrets, write private
files safely, and bound every download. No network, shell or install logic lives
here that could run code we did not write.
"""
