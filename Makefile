PIXI_CHECK := $(shell command -v pixi 2> /dev/null)
PIXI_CMD := $(if $(PIXI_CHECK),pixi,. ./scripts/site_env.sh && : "$${PIXI_SSM:?set PIXI_SSM or pixi_ssm in site.local.yaml}" && . r.load.dot "$${PIXI_SSM}" && pixi)

.PHONY: test lint typecheck conda-build conda-test test-publish test-publish-build publish publish-ssh publish-fortiers index-channel clean help

test:
	$(PIXI_CMD) run -e dev test

lint:
	$(PIXI_CMD) run -e dev lint

typecheck:
	$(PIXI_CMD) run -e dev typecheck

conda-build:
	$(PIXI_CMD) install -e packaging
	$(PIXI_CMD) run -e packaging conda-build

conda-test:
	CMC_STAT_PYTHON_VERSIONS="$${CMC_STAT_PYTHON_VERSIONS:-3.12 3.13 3.14}" $(PIXI_CMD) run -e packaging conda-test

test-publish:
	CMC_STAT_TEST_PUBLISH_SOURCE=prod $(PIXI_CMD) run -e packaging test-publish

test-publish-build:
	CMC_STAT_TEST_PUBLISH_SOURCE=build $(PIXI_CMD) run -e packaging test-publish

publish:
	$(PIXI_CMD) run -e packaging publish

publish-ssh:
	$(PIXI_CMD) run -e packaging publish-ssh

publish-fortiers:
	$(PIXI_CMD) run -e packaging publish-fortiers

index-channel:
	$(PIXI_CMD) run -e packaging index-channel

clean:
	@if [ -n "$$CI" ]; then \
		rm -rf .pixi .pixi-home .cache build dist; \
	else \
		$(PIXI_CMD) clean; \
		rm -rf build dist conda-recipe/recipe.yaml; \
	fi

help:
	@echo "test / lint / typecheck — editable pixi -e dev"
	@echo "conda-build / conda-test / publish-ssh — internal conda packaging"
	@echo "Packaging details: PACKAGING.md"
