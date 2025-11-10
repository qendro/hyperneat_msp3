ERL=erl
ERLC=erlc
SRC_DIR:=$(CURDIR)
EBIN_DIR:=$(CURDIR)/ebin
ERL_FLAGS:=-I $(SRC_DIR)
ERL_FILES:=$(filter %.erl,$(wildcard $(SRC_DIR)/*.erl))

$(EBIN_DIR):
	mkdir -p $(EBIN_DIR)

all: $(EBIN_DIR)
	$(ERLC) $(ERL_FLAGS) -o $(EBIN_DIR) $(ERL_FILES)

shell: all
	$(ERL) -pa $(EBIN_DIR) -pa $(SRC_DIR)

clean:
	rm -rf $(EBIN_DIR)

.PHONY: all shell clean
