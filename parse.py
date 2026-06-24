import argparse
def str2bool(v):
    """Used for boolean arguments in argparse; avoiding `store_true` and `store_false`."""
    if isinstance(v, bool): return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'): return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'): return False
    else: raise argparse.ArgumentTypeError('Boolean value expected.')


def parser_add_main_args(parser):
    #ode
    parser.add_argument('--solver', type=str, default='implicit_adams', choices=('euler', 'explicit_adams'),
                        help='Name of numerical solver.')
    # {"dopri8", "dopri5", "bosh3", "fehlberg2", "adaptive_heun", "euler", "midpoint", "heun2", "heun3", "rk4", "explicit_adams", "implicit_adams", "fixed_adams", "scipy_solver"}
    parser.add_argument("--tol_scale", default=1, type=float)
    parser.add_argument("--adjoint", default=False, type=bool)
    parser.add_argument("--channel_curv", default=True, type=bool)
    parser.add_argument("--ode", default="RFHND")
    parser.add_argument('--time', type=float, default=4)
    parser.add_argument('--N', type=int, default=2)
  
    # data
    parser.add_argument('--dataset', type=str, default='CoauthorshipCora')
    parser.add_argument('--device', type=int, default=0,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_prop', type=float, default=.5,
                        help='training label proportion')
    parser.add_argument('--valid_prop', type=float, default=.25,
                        help='validation label proportion')
    parser.add_argument('--runs', type=int, default=10, help='number of distinct runs')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument("--edgenet", default=True, type=bool)
    parser.add_argument("--damping", default=True, type=bool)
    parser.add_argument("--num_hid", default=128, type=int)
    parser.add_argument("--use_mlp_in", default=False, type=bool)
    parser.add_argument("--use_mlp_out", default=False, type=bool)
    parser.add_argument("--use_bn_in", default=True, type=bool)
    parser.add_argument("--use_bn_out", default=True, type=bool)
    # training
    parser.add_argument('--weight_decay', type=float, default=1e-1)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--display_step', type=int,
                        default=1, help='how often to print')


