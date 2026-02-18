from pygpu import *
import numpy as np
import matplotlib.pyplot as plt
import os

os.environ['PYOPENCL_COMPILER_OUTPUT'] = '1'

class ComPi:

    def __init__(self, cl_file:str, n_float_per_pixel:int, buffer_size:list[int, int], image_size:list[int, int]=None, cmap:str= "cubehelix"):
        self.cl_file = cl_file
        self.buffer_size = np.array(buffer_size)
        self.image_size = np.array(buffer_size if image_size is None else image_size)
        self.draw_return_type = np.zeros((self.image_size[1], self.image_size[0]))
        self.calc_return_type = np.zeros((self.buffer_size[1], self.buffer_size[0], n_float_per_pixel))
        self.cmap = cmap
        self.gpu = GPU()

        self.setup_figure()

    def setup_figure(self):
        px = 1/plt.rcParams['figure.dpi'] 
        self.fig = plt.figure(figsize=(self.image_size[0]*px, self.image_size[1]*px))
        self.fig.canvas.manager.set_window_title("float")
        #self.fig.canvas.toolbar.pack_forget()
        self.ax = self.fig.add_axes([0,0,1,1])
        self.ax.set_axis_off()

    def setup_gpu(self, program):
        self.gpu.set_program(self.cl_file, program)
        if program == "draw":
            self.gpu.set_return(self.draw_return_type)
        else:
            self.gpu.set_return(self.calc_return_type)
    
    def initial(self):
        self.setup_gpu("initial")
        return self.gpu(self.buffer_size[0], self.buffer_size[1])
    
    def next(self, previous):
        self.setup_gpu("next")
        return self.gpu(previous, self.buffer_size[0]*self.buffer_size[1])

    def draw(self, to_draw):
        self.setup_gpu("draw")
        return self.gpu(to_draw, self.buffer_size[0]*self.buffer_size[1], self.image_size[0], self.image_size[1])

    def loop(self, steps = -1):
        plt.ion()
        plt.show(block=False)
        plt.pause(.1)
        bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        mat = self.initial()
        draw_mat = self.draw(mat)
        im = self.ax.matshow(draw_mat, cmap = self.cmap, animated = True)

        i = 0
        while plt.fignum_exists(self.fig.number):
            if steps != -1 :
                if i>steps:
                    return
                i+=1

            result = self.next(mat)
            draw_mat = self.draw(result)
            mat = result

            self.fig.canvas.restore_region(bg)
            im.set(data=draw_mat)
            self.ax.draw_artist(im)
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

if __name__ == "__main__":    
    params =[
        ("kernels/sample.cl", 2, (500, 500), None, "plasma"),
        ("kernels/doublependulum.cl", 4, (500, 500), None, "plasma"),
        ("kernels/points.cl", 2, (5, 3), (500, 500), "plasma")
    ]

    pl = ComPi(*params[1])
    pl.loop()
