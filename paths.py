"""Where the SketchMapia microservices live (the generator measures QA and
GMDA with their code). Default: the SketchMapia-Microservices checkout next
to this repository; set SKETCHMAPIA_MICROSERVICES to use another one."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MICROSERVICES = os.path.abspath(os.environ.get(
    "SKETCHMAPIA_MICROSERVICES", os.path.join(HERE, "..", "SketchMapia-Microservices")))
