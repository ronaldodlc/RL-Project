import matlab.engine

eng = matlab.engine.start_matlab()


path = r"C:\Users\ronal\Documents\Ingieneria Informatica\4\TFG\VBA\VBA-toolbox-master"

eng.addpath(eng.genpath(path), nargout=0)

result = eng.which("VBA_setup")

print("VBA Toolbox path:", result)

eng.quit()