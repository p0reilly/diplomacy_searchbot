.PHONY: all compile clean dipcc protos nest

all: compile

# Target to build all internal code and resources (inference-only).
compile: | dipcc protos nest

dipcc:
	PYDIPCC_OUT_DIR=$(realpath ./fairdiplomacy) SKIP_TESTS=1 bash ./dipcc/compile.sh

protos:
	protoc conf/*.proto --python_out ./
	python3 heyhi/bin/patch_protos.py conf/*pb2.py
	realpath fva_starting_position.json > fva_starting_position.index

nest:
	pip3 install -e thirdparty/github/fairinternal/postman/nest/

test: | test_fast

test_fast: | compile
	@echo "Running fast (unit) tests"
	python3 -m pytest heyhi/ fairdiplomacy/ unit_tests/

clean:
	make -C dipcc clean
