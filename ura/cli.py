"""Declare the public CLI surface once, taking scalar types and defaults from the configuration."""


def add_scalars(parser, config, *names):
    for name in names:
        value = getattr(config, name)
        parser.add_argument("--" + name, type=type(value), default=value)
